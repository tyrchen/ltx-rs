//! Axum HTTP/SSE server embedding the LTFX Web Video Studio (`apps/studio/`).

use std::{
    collections::HashMap,
    convert::Infallible,
    fs,
    net::SocketAddr,
    path::{Path, PathBuf},
    sync::Arc,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::Result;
use axum::{
    Json, Router,
    extract::{Path as AxumPath, State},
    http::{HeaderValue, StatusCode, header},
    response::{
        IntoResponse, Response,
        sse::{Event, KeepAlive, Sse},
    },
    routing::{delete, get, post},
};
use ltfx_core::GenerationConfig;
use ltfx_metal_runtime::MetalContext;
use ltfx_pipeline::{
    CacheStatus, GenerationMetadata, LtxPipeline, ModelRegistry, ProgressEvent, ResidencyPolicy,
};
use rust_embed::RustEmbed;
use serde::{Deserialize, Serialize};
use tokio::sync::{Mutex, RwLock, broadcast};
use tokio_stream::{StreamExt as _, wrappers::BroadcastStream};
use tower_http::{cors::CorsLayer, services::ServeDir};
use uuid::Uuid;

#[derive(RustEmbed)]
#[folder = "../../apps/studio"]
struct StudioAssets;

#[derive(Debug, Clone)]
enum JobMessage {
    Progress(ProgressEvent),
    Complete(GenerationMetadata),
    Error(String),
}

struct JobEntry {
    tx: broadcast::Sender<JobMessage>,
    history: Mutex<Vec<JobMessage>>,
}

struct AppState {
    ctx: Arc<MetalContext>,
    registry: ModelRegistry,
    pipeline: Arc<LtxPipeline>,
    outputs_dir: PathBuf,
    gpu_lock: Arc<Mutex<()>>,
    last_used: Mutex<Instant>,
    jobs: RwLock<HashMap<String, Arc<JobEntry>>>,
    download_active: Mutex<bool>,
}

#[derive(Debug, Serialize)]
struct InfoResponse {
    device_name: String,
    supports_nax: bool,
    supports_residency_sets: bool,
    aot_metallib_kb: usize,
    max_working_set_mib: u64,
    current_allocated_mib: u64,
    cache: CacheStatus,
}

#[derive(Debug, Deserialize)]
struct GenerateRequest {
    prompt: String,
    #[serde(default = "default_h")]
    stage1_height: usize,
    #[serde(default = "default_w")]
    stage1_width: usize,
    #[serde(default = "default_frames")]
    num_frames: usize,
    #[serde(default = "default_fps")]
    frame_rate: f32,
    #[serde(default = "default_seed")]
    seed: u64,
    #[serde(default = "default_true")]
    two_stage: bool,
    #[serde(default = "default_true")]
    enable_audio: bool,
    #[serde(default = "default_text_ctx_len")]
    text_context_len: usize,
    #[serde(default)]
    fast_stage2: bool,
}

const fn default_h() -> usize {
    512
}
const fn default_w() -> usize {
    768
}
const fn default_frames() -> usize {
    49
}
const fn default_fps() -> f32 {
    24.0
}
const fn default_seed() -> u64 {
    42
}
const fn default_true() -> bool {
    true
}
const fn default_text_ctx_len() -> usize {
    1024
}

/// Builds the Axum router serving the embedded Studio UI and all `/api/*` endpoints.
#[cfg(test)]
pub fn build_router(
    ctx: Arc<MetalContext>,
    registry: ModelRegistry,
    outputs_dir: PathBuf,
) -> Router {
    let (router, _) = build_router_with_state(ctx, registry, outputs_dir);
    router
}

fn build_router_with_state(
    ctx: Arc<MetalContext>,
    registry: ModelRegistry,
    outputs_dir: PathBuf,
) -> (Router, Arc<AppState>) {
    let _ = fs::create_dir_all(&outputs_dir);
    let pipeline = Arc::new(
        LtxPipeline::with_residency_policy(ctx.clone(), registry.clone(), ResidencyPolicy::Auto)
            .unwrap_or_else(|e| panic!("failed to initialize Metal pipeline: {e}")),
    );
    let state = Arc::new(AppState {
        ctx,
        registry,
        pipeline,
        outputs_dir: outputs_dir.clone(),
        gpu_lock: Arc::new(Mutex::new(())),
        last_used: Mutex::new(Instant::now()),
        jobs: RwLock::new(HashMap::new()),
        download_active: Mutex::new(false),
    });

    let router = Router::new()
        .route("/", get(serve_index))
        .route("/assets/{*path}", get(serve_asset))
        .route("/api/info", get(api_info))
        .route("/api/cache/evict", post(api_cache_evict))
        .route("/api/models", get(api_models))
        .route("/api/models/download", post(api_models_download))
        .route("/api/generate", post(api_generate))
        .route("/api/jobs/{id}/events", get(api_job_events))
        .route("/api/outputs", get(api_outputs))
        .route("/api/outputs/{filename}", delete(api_delete_output))
        .nest_service("/media", ServeDir::new(outputs_dir))
        .layer(CorsLayer::permissive())
        .with_state(state.clone());
    (router, state)
}

/// Starts the embedded Studio HTTP/SSE server bound to `addr` with adaptive GPU weight caching
/// and 15-minute idle cache eviction (`clade:DES-421` P0.4).
///
/// # Errors
/// Returns an error if binding or serving fails.
pub async fn run_server(
    ctx: Arc<MetalContext>,
    registry: ModelRegistry,
    outputs_dir: PathBuf,
    addr: SocketAddr,
) -> Result<()> {
    let (app, state) = build_router_with_state(ctx, registry, outputs_dir);

    // Background idle-eviction watchdog (15 min idle -> free resident GPU weights).
    let evict_state = state.clone();
    tokio::spawn(async move {
        let idle_limit = Duration::from_secs(15 * 60);
        let mut tick = tokio::time::interval(Duration::from_secs(60));
        loop {
            tick.tick().await;
            if let Ok(_guard) = evict_state.gpu_lock.try_lock() {
                let elapsed = evict_state.last_used.lock().await.elapsed();
                if elapsed >= idle_limit {
                    let _ = evict_state.pipeline.evict_cache();
                }
            }
        }
    });

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}

async fn serve_index() -> Response {
    serve_embedded_file("index.html")
}

async fn serve_asset(AxumPath(path): AxumPath<String>) -> Response {
    serve_embedded_file(&path)
}

fn serve_embedded_file(path: &str) -> Response {
    match StudioAssets::get(path) {
        Some(content) => {
            let mime = mime_guess::from_path(path).first_or_octet_stream();
            let mut resp = content.data.into_owned().into_response();
            if let Ok(hv) = HeaderValue::from_str(mime.as_ref()) {
                resp.headers_mut().insert(header::CONTENT_TYPE, hv);
            }
            resp
        }
        None => (StatusCode::NOT_FOUND, "not found").into_response(),
    }
}

async fn api_info(State(state): State<Arc<AppState>>) -> Json<InfoResponse> {
    Json(InfoResponse {
        device_name: state.ctx.device_name(),
        supports_nax: state.ctx.supports_nax(),
        supports_residency_sets: state.ctx.supports_residency_sets(),
        aot_metallib_kb: state.ctx.aot_metallib_kb(),
        max_working_set_mib: state.ctx.recommended_max_working_set_mib(),
        current_allocated_mib: (state.ctx.current_allocated_bytes() as u64) / (1024 * 1024),
        cache: state.pipeline.cache_status(),
    })
}

async fn api_cache_evict(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let Ok(_gpu_guard) = state.gpu_lock.try_lock() else {
        return (
            StatusCode::CONFLICT,
            Json(serde_json::json!({"error": "generation currently in progress"})),
        );
    };
    let freed_mib = state.pipeline.evict_cache();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "evicted": true,
            "freed_mib": freed_mib,
            "cache": state.pipeline.cache_status(),
        })),
    )
}

async fn api_models(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    Json(state.registry.status())
}

async fn api_models_download(State(state): State<Arc<AppState>>) -> impl IntoResponse {
    let mut active = state.download_active.lock().await;
    if *active {
        return (
            StatusCode::OK,
            Json(serde_json::json!({"status": "already_running"})),
        );
    }
    *active = true;
    drop(active);

    let st = state.clone();
    tokio::spawn(async move {
        let _ = st.registry.download_missing(|_, _, _| {}).await;
        let mut active = st.download_active.lock().await;
        *active = false;
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({"status": "started"})),
    )
}

async fn api_generate(
    State(state): State<Arc<AppState>>,
    Json(req): Json<GenerateRequest>,
) -> Response {
    let prompt = req.prompt.trim().to_owned();
    if prompt.is_empty() {
        return (
            StatusCode::BAD_REQUEST,
            Json(serde_json::json!({"error": "prompt must not be empty"})),
        )
            .into_response();
    }

    if let Err(e) = state.registry.ensure_ready(req.two_stage, req.enable_audio) {
        return (
            StatusCode::PRECONDITION_FAILED,
            Json(serde_json::json!({"error": e.to_string()})),
        )
            .into_response();
    }

    let job_id = Uuid::new_v4().to_string();
    let (tx, _) = broadcast::channel(128);
    let entry = Arc::new(JobEntry {
        tx,
        history: Mutex::new(Vec::new()),
    });
    state
        .jobs
        .write()
        .await
        .insert(job_id.clone(), entry.clone());

    let cfg = GenerationConfig {
        seed: req.seed,
        stage1_height: req.stage1_height,
        stage1_width: req.stage1_width,
        num_frames: req.num_frames,
        frame_rate: req.frame_rate,
        two_stage: req.two_stage,
        enable_audio: req.enable_audio,
        text_context_len: req.text_context_len,
        fast_stage2: req.fast_stage2,
    };

    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let filename = format!("ltx25_{ts}_seed{}.mp4", cfg.seed);
    let out_path = state.outputs_dir.join(&filename);
    let st = state.clone();

    tokio::spawn(async move {
        let _gpu_guard = st.gpu_lock.lock().await;
        *st.last_used.lock().await = Instant::now();
        let pipe = st.pipeline.clone();
        let entry_bg = entry.clone();

        let join = tokio::task::spawn_blocking(move || {
            pipe.generate(&prompt, &cfg, &out_path, |ev| {
                let msg = JobMessage::Progress(ev);
                entry_bg.history.blocking_lock().push(msg.clone());
                let _ = entry_bg.tx.send(msg);
            })
        })
        .await;
        *st.last_used.lock().await = Instant::now();

        match join {
            Ok(Ok(meta)) => {
                let msg = JobMessage::Complete(meta);
                entry.history.lock().await.push(msg.clone());
                let _ = entry.tx.send(msg);
            }
            Ok(Err(e)) => {
                let msg = JobMessage::Error(e.to_string());
                entry.history.lock().await.push(msg.clone());
                let _ = entry.tx.send(msg);
            }
            Err(e) => {
                let msg = JobMessage::Error(format!("worker panicked: {e}"));
                entry.history.lock().await.push(msg.clone());
                let _ = entry.tx.send(msg);
            }
        }
    });

    (
        StatusCode::ACCEPTED,
        Json(serde_json::json!({"job_id": job_id})),
    )
        .into_response()
}

async fn api_job_events(
    State(state): State<Arc<AppState>>,
    AxumPath(id): AxumPath<String>,
) -> Response {
    let Some(entry) = state.jobs.read().await.get(&id).cloned() else {
        return (StatusCode::NOT_FOUND, "job not found").into_response();
    };

    let rx = entry.tx.subscribe();
    let replay: Vec<Result<Event, Infallible>> = entry
        .history
        .lock()
        .await
        .iter()
        .map(|m| Ok(job_msg_to_sse(m)))
        .collect();

    let live = BroadcastStream::new(rx).filter_map(|item| match item {
        Ok(msg) => Some(Ok::<Event, Infallible>(job_msg_to_sse(&msg))),
        Err(_) => None,
    });
    let stream = tokio_stream::iter(replay).chain(live);
    Sse::new(stream)
        .keep_alive(KeepAlive::default())
        .into_response()
}

fn job_msg_to_sse(msg: &JobMessage) -> Event {
    match msg {
        JobMessage::Progress(ev) => {
            let data = serde_json::to_string(ev).unwrap_or_default();
            Event::default().event("progress").data(data)
        }
        JobMessage::Complete(meta) => {
            let data = serde_json::to_string(meta).unwrap_or_default();
            Event::default().event("complete").data(data)
        }
        JobMessage::Error(err) => {
            let data = serde_json::json!({"error": err}).to_string();
            Event::default().event("job_error").data(data)
        }
    }
}

async fn api_outputs(State(state): State<Arc<AppState>>) -> Json<Vec<GenerationMetadata>> {
    Json(list_outputs(&state.outputs_dir))
}

async fn api_delete_output(
    State(state): State<Arc<AppState>>,
    AxumPath(filename): AxumPath<String>,
) -> StatusCode {
    if filename.contains('/') || filename.contains('\\') || filename.contains("..") {
        return StatusCode::BAD_REQUEST;
    }
    let mp4 = state.outputs_dir.join(&filename);
    let json = mp4.with_extension("json");
    let _ = fs::remove_file(&mp4);
    let _ = fs::remove_file(&json);
    StatusCode::NO_CONTENT
}

fn list_outputs(dir: &Path) -> Vec<GenerationMetadata> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut items = Vec::new();
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&p)
            && let Ok(meta) = serde_json::from_str::<GenerationMetadata>(&text)
            && dir.join(&meta.filename).exists()
        {
            items.push(meta);
        }
    }
    items.sort_by_key(|a| std::cmp::Reverse(a.created_at));
    items
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn studio_frontend_assets_and_router_are_valid() {
        assert!(StudioAssets::get("index.html").is_some());
        assert!(StudioAssets::get("style.css").is_some());
        assert!(StudioAssets::get("app.js").is_some());

        let ctx = Arc::new(MetalContext::new().unwrap());
        let reg = ModelRegistry::new(ltfx_pipeline::default_models_dir());
        let _router = build_router(ctx, reg, ltfx_pipeline::default_outputs_dir());
    }
}
