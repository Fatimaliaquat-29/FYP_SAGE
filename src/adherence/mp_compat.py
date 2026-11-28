"""Import MediaPipe without TensorFlow.

MediaPipe only uses TensorFlow for its API-doc generator and treats it as
optional: it catches ``ModuleNotFoundError``. On this machine a Windows
Application Control policy blocks one of TensorFlow's DLLs, which raises a
plain ``ImportError`` that MediaPipe does not catch, so ``import mediapipe``
fails. Marking TensorFlow as absent takes MediaPipe's documented "not
installed" path. It is only done when TensorFlow is not already loaded, so a
process that really uses TensorFlow (the LSTM fall model) is unaffected.
"""

import sys


def import_mediapipe():
    if "tensorflow" not in sys.modules:
        sys.modules["tensorflow"] = None  # -> ModuleNotFoundError inside mediapipe
        try:
            import mediapipe as mp
        finally:
            if sys.modules.get("tensorflow", 0) is None:
                del sys.modules["tensorflow"]
        return mp
    import mediapipe as mp
    return mp
