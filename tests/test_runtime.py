import types
import unittest

from runtime import apply_runtime_profile


class FakeTorch:
    def __init__(self, available=True, capability=(8, 0), hip=None):
        self.cuda = types.SimpleNamespace(
            is_available=lambda: available,
            get_device_capability=lambda *args: capability,
        )
        self.version = types.SimpleNamespace(cuda="12.8", hip=hip)
        self.backends = types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=False)),
            cudnn=types.SimpleNamespace(allow_tf32=False, benchmark=False),
        )


class RuntimeProfileTests(unittest.TestCase):
    def test_enables_tf32_and_cudnn_benchmark_only_when_requested(self):
        torch = FakeTorch()
        report = apply_runtime_profile(torch, "on", "on")
        self.assertTrue(torch.backends.cuda.matmul.allow_tf32)
        self.assertTrue(torch.backends.cudnn.allow_tf32)
        self.assertTrue(torch.backends.cudnn.benchmark)
        self.assertIn("TF32 enabled", report)
        self.assertIn("cuDNN benchmark enabled", report)

    def test_preserve_mode_does_not_change_existing_settings(self):
        torch = FakeTorch()
        report = apply_runtime_profile(torch)
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertFalse(torch.backends.cudnn.benchmark)
        self.assertIn("preserved", report.lower())

    def test_tf32_is_not_enabled_on_pre_ampere_gpu(self):
        torch = FakeTorch(capability=(7, 5))
        report = apply_runtime_profile(torch, "on")
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertIn("Ampere", report)

    def test_tf32_is_skipped_for_rocm(self):
        torch = FakeTorch(hip="6.2")
        report = apply_runtime_profile(torch, "on")
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertIn("ROCm", report)

    def test_tf32_is_skipped_without_cuda(self):
        torch = FakeTorch(available=False)
        report = apply_runtime_profile(torch, "on")
        self.assertFalse(torch.backends.cuda.matmul.allow_tf32)
        self.assertIn("CUDA is unavailable", report)

    def test_rejects_unknown_profile_values(self):
        with self.assertRaises(ValueError):
            apply_runtime_profile(FakeTorch(), tf32_mode="turbo")


if __name__ == "__main__":
    unittest.main()
