//! Unit tests for `plan1d` pass recording and transient aliasing soundness.

use super::params::{InlineBindings, PassBufferBinding, SUB_BUFFER_ALIGN};
use super::recorder::PassRecorder;

#[test]
fn inline_bindings_and_transient_aliasing_soundness() {
    let mut rec = PassRecorder::new();

    // Empty InlineBindings (len = 0)
    let b0 = InlineBindings::from_slice(&[]);
    assert!(b0.as_slice().is_empty());

    // Allocate 4 transient buffers with distinct liveness intervals:
    // t0: passes [0, 1] (512 B)
    // t1: passes [1, 2] (768 B) — overlaps t0
    // t2: passes [2, 3] (512 B) — disjoint from t0, should alias t0's slot!
    // t3: unused — omitted from memory plan
    let t0 = rec.alloc_transient(400).unwrap();
    let t1 = rec.alloc_transient(600).unwrap();
    let t2 = rec.alloc_transient(450).unwrap();
    let t3 = rec.alloc_transient(1024).unwrap();

    let p0 = InlineBindings::from_slice(&[PassBufferBinding::new(0, t0)]);
    assert_eq!(p0.as_slice().len(), 1);
    rec.record_liveness(0, p0.as_slice());

    let p1 = InlineBindings::from_slice(&[
        PassBufferBinding::new(0, t0),
        PassBufferBinding::with_offset(1, t1, 64),
    ]);
    assert_eq!(p1.as_slice().len(), 2);
    rec.record_liveness(1, p1.as_slice());

    let p2 =
        InlineBindings::from_slice(&[PassBufferBinding::new(0, t1), PassBufferBinding::new(1, t2)]);
    assert_eq!(p2.as_slice().len(), 2);
    rec.record_liveness(2, p2.as_slice());

    let p3 = InlineBindings::from_slice(&[
        PassBufferBinding::new(0, t2),
        PassBufferBinding::new(1, t2),
        PassBufferBinding::new(2, t2),
        PassBufferBinding::new(3, t2),
        PassBufferBinding::new(4, t2),
        PassBufferBinding::new(5, t2),
    ]);
    assert_eq!(p3.as_slice().len(), 6);
    rec.record_liveness(3, p3.as_slice());

    let plan = rec.transient_memory_plan();

    assert!(plan.offset_of(t3).is_none());
    assert_eq!(plan.offset_of(t0), Some(0));
    assert_eq!(plan.offset_of(t2), Some(0));
    assert!(plan.offset_of(t1).unwrap() >= 512);
    assert_eq!(plan.offset_of(t1).unwrap() % SUB_BUFFER_ALIGN, 0);
    assert_eq!(plan.savings_bytes(), 512);
    assert_eq!(
        plan.peak_bytes() + plan.savings_bytes(),
        plan.unaliased_bytes()
    );
}
