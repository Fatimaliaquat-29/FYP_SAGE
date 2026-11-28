"""Tests for vlm_eval/llama_server.py.

The log lines below are SYNTHETIC, written to resemble llama.cpp's startup log;
they test the parser's logic, not that a real CUDA build prints exactly this.
start/stop are exercised against a tiny Python HTTP server standing in for
llama-server -- no GPU or model involved.
"""

import shutil
import socket
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
for p in (str(HERE.parent), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import llama_server as ls  # noqa: E402

CUDA_LOG = textwrap.dedent("""\
    ggml_cuda_init: found 1 CUDA devices:
      Device 0: NVIDIA GeForce RTX 4050 Laptop GPU, compute capability 8.9, VMM: yes
    load_tensors: offloading 36 repeating layers to GPU
    load_tensors: offloaded 37/37 layers to GPU
    load_tensors:        CUDA0 model buffer size =  2300.50 MiB
    llama_kv_cache:      CUDA0 KV buffer size =  1152.00 MiB
    clip_model_loader: model name:   Qwen3-VL-4B-Instruct
    clip_ctx: CLIP using CUDA0 backend
    srv    load_model: loaded multimodal model, 'C:/cache/mmproj-Qwen3-VL-4B-Instruct-F16.gguf'
    main: server is listening on http://127.0.0.1:8080
    """)


def _free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class ParseLogTests(unittest.TestCase):
    def test_cuda_log(self):
        info = ls.parse_log(CUDA_LOG)
        self.assertEqual(info["cuda_devices"], 1)
        self.assertIn("RTX 4050", info["gpu_names"][0])
        self.assertEqual(info["layers_offloaded"], "37/37")
        self.assertTrue(info["all_layers_on_gpu"])
        self.assertEqual(info["gpu_buffers_mib"], 3452.5)
        self.assertTrue(info["mmproj_loaded"])
        self.assertEqual(info["mmproj_backend"], "CUDA0")
        self.assertTrue(info["mmproj_file"].endswith("mmproj-Qwen3-VL-4B-Instruct-F16.gguf"))
        self.assertTrue(info["listening"])
        self.assertFalse(info["oom"])

    def test_partial_offload_is_not_all(self):
        self.assertFalse(ls.parse_log("load_tensors: offloaded 20/37 layers to GPU")["all_layers_on_gpu"])

    def test_cpu_only_log_says_nothing_true(self):
        info = ls.parse_log("load_tensors: CPU_Mapped model buffer size = 2300 MiB\nserver is listening on x")
        self.assertIsNone(info["cuda_devices"])
        self.assertIsNone(info["all_layers_on_gpu"])
        self.assertIsNone(info["mmproj_loaded"])
        self.assertEqual(info["gpu_buffers_mib"], 0.0)

    def test_vulkan_detected(self):
        self.assertEqual(ls.parse_log("ggml_vulkan: Found 1 Vulkan devices:")["vulkan_devices"], 1)

    def test_mmproj_failure_is_not_reported_as_loaded(self):
        log = "clip_model_loader: model name: x\nsrv load_model: failed to load multimodal model, 'mmproj.gguf'"
        self.assertFalse(ls.parse_log(log)["mmproj_loaded"])

    def test_oom(self):
        for line in ("ggml_backend_cuda_buffer_type_alloc_buffer: allocating 4000 MiB on device 0: "
                     "cudaMalloc failed: out of memory", "llama_init_from_model: failed to allocate compute buffers"):
            self.assertTrue(ls.parse_log(line)["oom"], line)


class EnvironmentTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _exe_with(self, *libs):
        d = self.tmp / "_".join(libs or ("none",))
        d.mkdir()
        exe = d / ls.EXE_NAME
        exe.write_bytes(b"")
        for lib in libs:
            (d / lib).write_bytes(b"")
        return exe

    def test_backend_detection(self):
        self.assertEqual(ls.backend_of(self._exe_with("ggml-base.dll", "ggml-cuda.dll", "ggml-cpu-x64.dll")), "cuda")
        self.assertEqual(ls.backend_of(self._exe_with("ggml-base.dll", "ggml-vulkan.dll")), "vulkan")
        self.assertEqual(ls.backend_of(self._exe_with("ggml-base.dll", "ggml-cpu-haswell.dll")), "cpu")
        self.assertEqual(ls.backend_of(self._exe_with("libggml-cuda.so")), "cuda")
        self.assertEqual(ls.backend_of(self._exe_with()), "unknown")

    def test_find_exe_from_env(self):
        exe = self._exe_with("ggml-cuda.dll")
        with mock.patch.dict("os.environ", {"SAGE_LLAMA_SERVER": str(exe)}):
            self.assertEqual(ls.find_server_exe(), exe)
        self.assertEqual(ls.find_server_exe(str(exe)), exe)

    def test_nvidia_smi_parsing(self):
        gpus = ls.parse_nvidia_smi("NVIDIA GeForce RTX 4050 Laptop GPU, 566.14, 6141, 3900\n")
        self.assertEqual(gpus, [{"name": "NVIDIA GeForce RTX 4050 Laptop GPU", "driver": "566.14",
                                 "memory_total_mib": 6141, "memory_used_mib": 3900}])
        self.assertEqual(ls.parse_nvidia_smi("garbage"), [])

    def test_build_command(self):
        cmd = ls.build_command("llama-server")
        self.assertEqual(cmd[:3], ["llama-server", "-hf", ls.DEFAULT_HF])
        for flag, val in (("-ngl", "99"), ("-c", "8192"), ("--port", "8080"), ("--parallel", "1")):
            self.assertEqual(cmd[cmd.index(flag) + 1], val)
        local = ls.build_command("llama-server", model="m.gguf", mmproj="mm.gguf", ctx=4096)
        self.assertEqual(local[1:5], ["-m", "m.gguf", "--mmproj", "mm.gguf"])
        self.assertNotIn("-hf", local)
        self.assertEqual(local[local.index("-c") + 1], "4096")

    def test_port_free(self):
        port = _free_port()
        self.assertTrue(ls.port_free(port))
        s = socket.socket()
        s.bind(("127.0.0.1", port))
        s.listen(1)
        try:
            self.assertFalse(ls.port_free(port))
        finally:
            s.close()


FAKE_SERVER = textwrap.dedent("""\
    import sys, time
    from http.server import BaseHTTPRequestHandler, HTTPServer
    port, mode = int(sys.argv[1]), sys.argv[2]
    print("ggml_cuda_init: found 1 CUDA devices:", flush=True)
    if mode == "oom":
        print("cudaMalloc failed: out of memory", flush=True)
        sys.exit(1)
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            self.send_response(200); self.end_headers(); self.wfile.write(b'{"status":"ok"}')
    print("main: server is listening on http://127.0.0.1:%d" % port, flush=True)
    HTTPServer(("127.0.0.1", port), H).serve_forever()
    """)


class StartStopTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.script = self.tmp / "fake_llama.py"
        self.script.write_text(FAKE_SERVER, encoding="utf-8")
        self.state = mock.patch.object(ls, "STATE_DIR", self.tmp / "state")
        self.pidf = mock.patch.object(ls, "PID_FILE", self.tmp / "state" / "pid.json")
        self.state.start()
        self.pidf.start()

    def tearDown(self):
        ls.stop(log=lambda *_: None)
        self.pidf.stop()
        self.state.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_start_health_stop(self):
        port = _free_port()
        res = ls.start([sys.executable, str(self.script), str(port), "ok"], port, wait_s=30,
                       log=lambda *_: None, poll_s=0.2)
        self.assertTrue(res["ok"], res)
        self.assertEqual(res["log_info"]["cuda_devices"], 1)
        self.assertTrue(ls.PID_FILE.exists())
        self.assertTrue(ls.pid_alive(res["pid"]))
        self.assertTrue(ls.stop(log=lambda *_: None))
        time.sleep(0.3)
        self.assertFalse(ls.pid_alive(res["pid"]))
        self.assertFalse(ls.PID_FILE.exists())

    def test_crash_reports_oom_and_clears_pid_file(self):
        port = _free_port()
        res = ls.start([sys.executable, str(self.script), str(port), "oom"], port, wait_s=30,
                       log=lambda *_: None, poll_s=0.2)
        self.assertFalse(res["ok"])
        self.assertIn("out of memory", res["reason"])
        self.assertFalse(ls.PID_FILE.exists())

    def test_port_in_use_refused(self):
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(1)
        port = s.getsockname()[1]
        try:
            res = ls.start([sys.executable, "-c", "pass"], port, wait_s=5, log=lambda *_: None)
        finally:
            s.close()
        self.assertFalse(res["ok"])
        self.assertIn("in use", res["reason"])

    def test_unlaunchable_binary_reported_not_raised(self):
        res = ls.start([str(self.tmp / "does_not_exist.exe")], _free_port(), wait_s=5, log=lambda *_: None)
        self.assertFalse(res["ok"])
        self.assertIn("could not launch", res["reason"])

    def test_stop_without_pid_file_touches_nothing(self):
        self.assertFalse(ls.stop(log=lambda *_: None))


if __name__ == "__main__":
    unittest.main()
