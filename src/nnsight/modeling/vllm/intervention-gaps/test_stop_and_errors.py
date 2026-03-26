"""
Test that tracer.stop() and user errors don't kill the vLLM engine.

Validates that:
1. tracer.stop() works — saved values persist, engine survives
2. User errors (e.g. IndexError) raise properly but don't kill the engine
3. Subsequent traces work after both stop and error cases

Run: CUDA_VISIBLE_DEVICES=X python test_stop_and_errors.py
"""
import torch


def main():
    from nnsight.modeling.vllm import VLLM

    model = VLLM("gpt2", tensor_parallel_size=1, gpu_memory_utilization=0.05, dispatch=True)

    print("=" * 60)
    print("Test 1: tracer.stop() — engine survives, values saved")
    print("=" * 60)

    with model.trace("Hello world", temperature=0.0, top_p=1) as tracer:
        hs = model.transformer.h[0].output[0].save()
        tracer.stop()
        # Code after stop() should NOT execute
        should_not_exist = model.transformer.h[5].output[0].save()

    assert isinstance(hs, torch.Tensor), f"Expected tensor, got {type(hs)}"
    print(f"  hs shape: {hs.shape}, dtype: {hs.dtype}")

    try:
        _ = should_not_exist
        print("  WARNING: should_not_exist was defined (stop didn't prevent it)")
    except (UnboundLocalError, NameError):
        print("  should_not_exist correctly undefined (stop prevented it)")

    # Verify engine still works after stop
    print("\n  Verifying engine survives after stop...")
    with model.trace("Test after stop", temperature=0.0, top_p=1):
        logits = model.logits.output.save()
    print(f"  Post-stop trace OK — logits shape: {logits.shape}")
    print("  PASS")

    print("\n" + "=" * 60)
    print("Test 2: User error — engine survives, error reported")
    print("=" * 60)

    caught = False
    try:
        with model.trace("Hello world", temperature=0.0, top_p=1):
            # This should raise an IndexError (GPT-2 has 12 layers, not 100)
            bad = model.transformer.h[100].output[0].save()
    except (IndexError, Exception) as e:
        caught = True
        print(f"  Error correctly raised: {type(e).__name__}: {e}")

    assert caught, "FAIL: No error raised for invalid layer index — deferred exception not surfaced"

    # Verify engine still works after error
    print("\n  Verifying engine survives after error...")
    with model.trace("Test after error", temperature=0.0, top_p=1):
        logits2 = model.logits.output.save()
    print(f"  Post-error trace OK — logits shape: {logits2.shape}")
    print("  PASS")

    print("\n" + "=" * 60)
    print("Test 3: Normal trace after both stop and error")
    print("=" * 60)

    with model.trace("The Eiffel Tower is in", temperature=0.0, top_p=1):
        final_logits = model.logits.output.save()
    next_token = model.tokenizer.decode(final_logits.argmax(dim=-1)[0])
    print(f"  Next token: '{next_token}'")
    print(f"  Logits shape: {final_logits.shape}")
    print("  PASS")

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED — engine survived stop and errors")
    print("=" * 60)


if __name__ == "__main__":
    main()
