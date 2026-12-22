//! Keeps the large GPU buffers of a context in memory on macOS while a model
//! runs.
//!
//! macOS sees no use of a Metal buffer that only the GPU reads, so under
//! memory pressure it compresses such buffers first. Weights do not get
//! smaller, and every pass over the model unpacks them again. A residency set
//! that asks for its buffers keeps them wired.
//!
//! wgpu does not show the Metal buffer behind its own, so a context that pins
//! makes its large storage buffers itself and hands them to wgpu. The set then
//! holds them from their creation until the tensor or the pool lets go of
//! them. The request stands while a [`PinHold`] lives and for
//! [`PinOptions::idle`] after the last one, then the memory goes back to
//! macOS. Needs macOS 15 or iOS 18 and a GPU that shares the memory of the
//! host; elsewhere nothing here does anything.

use std::sync::Arc;
use std::time::Duration;

use crate::metal::Pins;

/// `1` pins the large GPU buffers of every context, `0` keeps
/// [`WgpuContext::pin_buffers`](crate::WgpuContext::pin_buffers) from it.
pub const PIN_ENV: &str = "FERROTENSOR_PIN";

/// How long and how much a context pins (see
/// [`WgpuContext::pin_buffers`](crate::WgpuContext::pin_buffers)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PinOptions {
    /// Time from the end of the last [`PinHold`] to the end of the request.
    pub idle: Duration,
    /// Bytes to leave free below the working set size that Metal recommends,
    /// for the buffers outside the set and the other programs that draw.
    pub reserve: u64,
}

impl Default for PinOptions {
    fn default() -> Self {
        Self {
            idle: Duration::from_secs(20),
            reserve: 512 << 20,
        }
    }
}

/// What a context pins.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PinnedBytes {
    /// Bytes in the residency set.
    pub pinned: u64,
    /// Bytes of all buffers large enough for it. More than `pinned` when they
    /// do not fit below the limit.
    pub wanted: u64,
}

/// Keeps the pinned buffers of a context in memory while it lives; see
/// [`WgpuContext::hold_pins`](crate::WgpuContext::hold_pins).
#[derive(Debug)]
#[must_use = "the request ends some time after the hold is dropped"]
pub struct PinHold(Option<Arc<Pins>>);

impl PinHold {
    pub(crate) fn new(pins: Option<&Arc<Pins>>) -> Self {
        if let Some(pins) = pins {
            pins.begin();
        }
        Self(pins.cloned())
    }
}

impl Drop for PinHold {
    fn drop(&mut self) {
        if let Some(pins) = &self.0 {
            pins.finish();
        }
    }
}

/// What the value of [`PIN_ENV`] asks for; `None` when it says nothing.
pub(crate) fn pin_from_env_value(value: Option<&str>) -> Option<bool> {
    match value.map(str::trim) {
        Some("1" | "on" | "true" | "yes") => Some(true),
        Some("0" | "off" | "false" | "no") => Some(false),
        _ => None,
    }
}

/// Which buffers fit below `limit`, given as (is a weight, bytes) in the order
/// they were made: the weights first, then the others, each if it still fits.
#[cfg(any(test, target_vendor = "apple"))]
pub(crate) fn choose(buffers: &[(bool, u64)], limit: u64) -> Vec<bool> {
    let mut left = limit;
    let mut chosen = vec![false; buffers.len()];
    for weights in [true, false] {
        for (chosen, &(weight, bytes)) in chosen.iter_mut().zip(buffers) {
            if weight == weights && bytes <= left {
                left -= bytes;
                *chosen = true;
            }
        }
    }
    chosen
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_environment_value_says_on_off_or_nothing() {
        assert_eq!(pin_from_env_value(Some(" 1 ")), Some(true));
        assert_eq!(pin_from_env_value(Some("off")), Some(false));
        assert_eq!(pin_from_env_value(Some("0")), Some(false));
        assert_eq!(pin_from_env_value(Some("")), None);
        assert_eq!(pin_from_env_value(None), None);
    }

    #[test]
    fn weights_take_the_room_first_and_the_rest_what_is_left() {
        let made = [(false, 40), (true, 30), (false, 20), (true, 30)];
        assert_eq!(choose(&made, 200), [true; 4], "all fit");
        assert_eq!(choose(&made, 120), [true; 4], "the limit itself counts");
        assert_eq!(choose(&made, 119), [true, true, false, true]);
        assert_eq!(choose(&made, 85), [false, true, true, true]);
        assert_eq!(choose(&made, 45), [false, true, false, false]);
        assert_eq!(choose(&made, 0), [false; 4]);
        assert_eq!(choose(&[], 10), [false; 0]);
    }
}
