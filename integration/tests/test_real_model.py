"""Optional real-artifact acceptance; never substitute mock detections."""
import time
import unittest
from integration.server import Detector, Runtime, ROOT

MODEL=ROOT/'perception/models/yoloe-26n-seg.onnx'

@unittest.skipUnless(MODEL.exists() and (ROOT/'perception/build/detect_worker').exists(), 'Install model and build worker')
class RealModelTests(unittest.TestCase):
    def test_sample_inference_and_loaded_vocabulary(self):
        detector=Detector(MODEL, ROOT/'perception/build/detect_worker')
        self.addCleanup(detector.close)
        runtime=Runtime(detector=detector)
        self.addCleanup(runtime.pipeline.db.close)
        started=time.perf_counter()
        result=runtime.handle('/sample', dict(sessionID='real-model-test',frameID=1))
        self.assertEqual(result['source'],'sample')
        self.assertEqual(result['status'],'found')
        self.assertEqual(result['distanceMeters'],-1)
        people=[d for d in result['detections'] if d['class']=='person']
        self.assertTrue(people)
        self.assertGreater(people[0]['conf'],.8)
        self.assertLess(abs(people[0]['bbox'][0]-192.3),2)
        self.assertIn('Sample photo:',result['message'])
        frame=detector.detect((ROOT/'perception/assets/original.png').read_bytes())
        frame.update(sessionID='real-model-test',frameID=2,timestamp=time.monotonic(),trackingNormal=True)
        if len(detector.classes)==15:
            self.assertNotIn('water bottle',detector.classes)
            self.assertEqual(runtime.pipeline.process(frame,'water bottle',detector.classes)['status'],'unavailable')
        print(f'Real-model sample and repeat inference completed in {time.perf_counter()-started:.3f}s')
