//! Diffusion sigma schedules and FP32 Euler / Ancestral Euler SDE samplers matching
//! `Lightricks/LTX-2` (`ltx_pipelines/utils/constants.py` and `distilled.py`).

use crate::LtfxError;

/// Official LTX-2.5 Stage-1 distilled 8-step sigma schedule.
pub const DISTILLED_SIGMA_VALUES: [f32; 9] = [
    1.0, 0.993_75, 0.9875, 0.981_25, 0.975, 0.909_375, 0.725, 0.421_875, 0.0,
];

/// Official LTX-2.5 Stage-2 super-resolution distilled 3-step sigma schedule.
pub const STAGE_2_DISTILLED_SIGMA_VALUES: [f32; 4] = [0.909_375, 0.725, 0.421_875, 0.0];

/// Tiled-data-parallel Stage-2 distilled sigma schedule.
pub const TDP_DISTILLED_SIGMA_VALUES: [f32; 3] = [0.625, 0.4, 0.0];

/// Default ancestral SDE noise injection factor for LTX-2.5 (`eta = 1.0`).
pub const ANCESTRAL_ETA: f32 = 1.0;

/// Default ancestral noise scale (`s_noise = 1.0`).
pub const ANCESTRAL_S_NOISE: f32 = 1.0;

/// Seed offset for Stage-1 ancestral noise draws (prevents correlation with initial latent noise).
pub const ANCESTRAL_NOISE_SEED_OFFSET: u64 = 10_000;

/// Seed offset for Stage-2 ancestral noise draws.
pub const ANCESTRAL_STAGE_2_NOISE_SEED_OFFSET: u64 = 20_000;

/// Performs a deterministic Flow Matching Euler step in FP32:
/// `next = sample + (sigma_next - sigma) * velocity`.
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if slice lengths do not match.
pub fn euler_step_f32(
    sample: &[f32],
    velocity: &[f32],
    sigma: f32,
    sigma_next: f32,
    out: &mut [f32],
) -> Result<(), LtfxError> {
    if sample.len() != velocity.len() || sample.len() != out.len() {
        return Err(LtfxError::InvalidShape(format!(
            "euler_step_f32 length mismatch: sample={} velocity={} out={}",
            sample.len(),
            velocity.len(),
            out.len()
        )));
    }
    let dt = sigma_next - sigma;
    for i in 0..sample.len() {
        out[i] = sample[i].mul_add(1.0, dt * velocity[i]);
    }
    Ok(())
}

/// Computes the exact LTX-2.5 Flow-Matching Ancestral Euler SDE step in FP32.
///
/// Given current noisy sample $x_t$ at noise level $\sigma$, predicted velocity $v$,
/// target noise level $\sigma_{\text{next}}$, and unit Gaussian noise $\epsilon$:
/// 1. Clean prediction: $\hat{x}_0 = x_t - \sigma \cdot v$
/// 2. When $\sigma_{\text{next}} == 0$ or $\eta == 0$, reduces to exact deterministic Euler:
///    $x_{t+1} = x_t + (\sigma_{\text{next}} - \sigma) v$.
/// 3. Otherwise, with variance-preserving ancestral injection:
///    - $\sigma_{\text{up}} = \min\left(\sigma_{\text{next}}, \eta \sqrt{\frac{\sigma_{\text{next}}^2 (\sigma^2 - \sigma_{\text{next}}^2)}{\sigma^2}}\right)$
///    - $\sigma_{\text{down}} = \sqrt{\max(0, \sigma_{\text{next}}^2 - \sigma_{\text{up}}^2)}$
///    - $x_{t+1} = x_t + (\sigma_{\text{down}} - \sigma) v + \sigma_{\text{up}} \cdot s_{\text{noise}} \cdot \epsilon$
///
/// # Errors
/// Returns [`LtfxError::InvalidShape`] if slice lengths disagree or sigmas are invalid.
#[allow(clippy::too_many_arguments)]
pub fn ancestral_euler_step_f32(
    sample: &[f32],
    velocity: &[f32],
    noise: &[f32],
    sigma: f32,
    sigma_next: f32,
    eta: f32,
    s_noise: f32,
    out: &mut [f32],
) -> Result<(), LtfxError> {
    if sample.len() != velocity.len() || sample.len() != noise.len() || sample.len() != out.len() {
        return Err(LtfxError::InvalidShape(format!(
            "ancestral_euler_step_f32 length mismatch: sample={} velocity={} noise={} out={}",
            sample.len(),
            velocity.len(),
            noise.len(),
            out.len()
        )));
    }
    if sigma < 0.0 || sigma_next < 0.0 || sigma_next > sigma + 1e-6 {
        return Err(LtfxError::InvalidConfig(format!(
            "invalid sigma transition: {sigma} -> {sigma_next}"
        )));
    }

    if sigma_next <= 0.0 || eta <= 0.0 || sigma <= 0.0 {
        return euler_step_f32(sample, velocity, sigma, sigma_next, out);
    }

    let s2 = f64::from(sigma) * f64::from(sigma);
    let sn2 = f64::from(sigma_next) * f64::from(sigma_next);
    let sigma_up =
        (f64::from(eta) * ((sn2 * (s2 - sn2).max(0.0)) / s2).sqrt()).min(f64::from(sigma_next));
    let sigma_down = (sn2 - sigma_up * sigma_up).max(0.0).sqrt();

    #[allow(clippy::cast_possible_truncation)]
    let dt = (sigma_down - f64::from(sigma)) as f32;
    #[allow(clippy::cast_possible_truncation)]
    let noise_coeff = (sigma_up * f64::from(s_noise)) as f32;

    for i in 0..sample.len() {
        out[i] = sample[i] + dt * velocity[i] + noise_coeff * noise[i];
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn distilled_schedules_are_strictly_decreasing() {
        for w in DISTILLED_SIGMA_VALUES.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert_eq!(*DISTILLED_SIGMA_VALUES.last().unwrap(), 0.0);

        for w in STAGE_2_DISTILLED_SIGMA_VALUES.windows(2) {
            assert!(w[0] > w[1]);
        }
        assert_eq!(*STAGE_2_DISTILLED_SIGMA_VALUES.last().unwrap(), 0.0);
    }

    #[test]
    fn ancestral_step_reduces_to_euler_at_final_step_or_eta_zero() {
        let x = [1.0_f32, -2.0, 0.5, 3.25];
        let v = [0.25_f32, 0.5, -1.0, 0.1];
        let eps = [0.7_f32, -0.3, 1.2, -0.8];
        let mut out_a = [0.0_f32; 4];
        let mut out_e = [0.0_f32; 4];

        ancestral_euler_step_f32(&x, &v, &eps, 0.421_875, 0.0, 1.0, 1.0, &mut out_a).unwrap();
        euler_step_f32(&x, &v, 0.421_875, 0.0, &mut out_e).unwrap();
        assert_eq!(out_a, out_e);

        ancestral_euler_step_f32(&x, &v, &eps, 0.9, 0.7, 0.0, 1.0, &mut out_a).unwrap();
        euler_step_f32(&x, &v, 0.9, 0.7, &mut out_e).unwrap();
        assert_eq!(out_a, out_e);
    }

    #[test]
    fn ancestral_step_injects_expected_noise() {
        let x = [1.0_f32; 4];
        let v = [0.0_f32; 4];
        let eps = [1.0_f32; 4];
        let mut out = [0.0_f32; 4];
        ancestral_euler_step_f32(&x, &v, &eps, 0.9, 0.7, 1.0, 1.0, &mut out).unwrap();
        for val in out {
            assert!(val > 1.0);
        }
    }
}
