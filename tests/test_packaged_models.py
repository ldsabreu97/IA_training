"""Check the tracked archive and compare CPU inference on synthetic data."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import onnx
import onnxruntime as ort
import torch

from core.trainers.train_facial_emotion_gisam import EmotionCNN, LABELS

ARCHIVE = Path(__file__).resolve().parents[1] / "core/trainers/models_mejorado.zip"
# Update deliberately when replacing the tracked model bundle.
ARCHIVE_SHA256 = "3573de3587403462c330c73b085fd0ea70109c577254358fbe78465b23755e9e"


def test_packaged_models_match_on_cpu():
    archive = ARCHIVE.read_bytes()
    assert sha256(archive).hexdigest() == ARCHIVE_SHA256
    with ZipFile(BytesIO(archive)) as bundle:
        assert bundle.testzip() is None
        report = json.loads(bundle.read("models_mejorado/training_report.json"))
        assert tuple(report["labels"]) == LABELS
        exported = bundle.read("models_mejorado/face_emotion.onnx")
        onnx.checker.check_model(exported)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        session = ort.InferenceSession(
            exported, sess_options=options, providers=["CPUExecutionProvider"]
        )
        name = session.get_inputs()[0].name
        samples = [
            np.zeros((1, 1, 48, 48), dtype=np.float32),
            np.random.default_rng(42).random((4, 1, 48, 48), dtype=np.float32),
        ]
        for variant in ("best", "final"):
            payload = bundle.read(f"models_mejorado/face_emotion_{variant}.pth")
            checkpoint = torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
            assert tuple(checkpoint["labels"]) == LABELS
            model = EmotionCNN()
            model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            model.eval()
            with torch.inference_mode():
                for x in samples:
                    actual = session.run(None, {name: x})[0]
                    expected = model(torch.from_numpy(x)).numpy()
                    assert actual.shape == expected.shape == (len(x), len(LABELS))
                    assert np.isfinite(actual).all() and np.isfinite(expected).all()
                    np.testing.assert_allclose(actual, expected, rtol=5e-3, atol=5e-4)
