import copy
import math
import unittest
from integration.pipeline import Pipeline, replay_frame, REPLAY_CLASSES, measured_depth, world_point, displayed_box
from integration.server import Runtime

class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.pipeline = Pipeline()
        self.addCleanup(self.pipeline.db.close)

    def frame(self, step=2, stamp=1):
        return replay_frame(step, 'session-a', int(stamp), stamp)

    def run_frame(self, frame, **kwargs):
        return self.pipeline.process(frame, 'water bottle', REPLAY_CLASSES, **kwargs)

    def test_replay_runs_guidance_and_memory(self):
        results = [self.run_frame(self.frame(i, i+1)) for i in range(5)]
        self.assertEqual([r['status'] for r in results], ['searching','found','found','hazard','searching'])
        self.assertTrue(all(r['message'].startswith('Replay:') for r in results))
        self.assertIn('left', results[1]['message'])
        self.assertIn('ahead', results[2]['message'])
        self.assertAlmostEqual(results[2]['distanceMeters'], math.hypot(.8,.04))
        self.assertIn('was seen', results[4]['message'])

    def test_no_depth_never_invents_meters(self):
        frame = self.frame(); del frame['depth']
        result = self.run_frame(frame)
        self.assertEqual(result['distanceMeters'], -1)
        self.assertIn('distance unavailable', result['message'])
        self.assertEqual(self.pipeline.db.execute('SELECT count(*) FROM locations').fetchone()[0], 0)

    def test_low_confidence_and_invalid_depth(self):
        f = self.frame()
        f['depth']['confidence'] = [0]*48
        self.assertIsNone(measured_depth(f, f['detections'][0]['bbox']))
        f['depth']['confidence'] = [2]*48
        f['depth']['values'] = [None, -1, float('nan'), 0]*12
        self.assertEqual(self.run_frame(f)['distanceMeters'], -1)

    def test_coordinate_axes_and_translation(self):
        f = self.frame()
        f['cameraToWorld'][12:15] = [2,3,4]
        self.assertEqual(world_point(f, [310,230,330,250], 2), [2,3,2])
        point = world_point(f, [410,130,430,150], 2)
        self.assertEqual(point, [2.4,3.4,2])

    def test_rotation_and_hazard_alias(self):
        f = self.frame(3)
        f['detections'][0]['class'] = 'table'
        self.assertEqual(self.run_frame(f)['status'], 'hazard')
        f['portrait'] = True
        self.assertEqual(displayed_box(f, [10,20,50,100]), [380,10,460,50])

    def test_session_reset_and_expired_memory(self):
        self.run_frame(self.frame())
        for session, stamp in [('session-b',2), ('session-a',40)]:
            f = self.frame(4,stamp); f['sessionID'] = session
            self.assertNotIn('was seen', self.run_frame(f)['message'])

    def test_stale_tracking_unsupported_and_personal_rejection(self):
        f = self.frame()
        self.assertEqual(self.run_frame(f, selected=-1)['status'], 'searching')
        self.assertEqual(self.run_frame(f)['status'], 'unavailable')
        f = self.frame(stamp=2); f['trackingNormal'] = False
        self.assertEqual(self.run_frame(f)['status'], 'unavailable')
        f = self.frame(stamp=3)
        self.assertEqual(self.pipeline.process(f,'spaceship',REPLAY_CLASSES)['status'], 'unavailable')

    def test_invalid_inputs(self):
        for mutate in [lambda f: f.update(image_w=0),
                       lambda f: f['detections'][0].update(conf=float('nan')),
                       lambda f: f['detections'][0].update(bbox=[0,0,900,10]),
                       lambda f: f.update(intrinsics=[0]*9),
                       lambda f: f['depth'].update(values=[])]:
            f = self.frame(); mutate(f)
            with self.assertRaises(ValueError): self.run_frame(f)

class RuntimeTests(unittest.TestCase):
    def test_modes_cannot_silently_fallback(self):
        runtime = Runtime(replay=True)
        self.addCleanup(runtime.pipeline.db.close)
        with self.assertRaises(ValueError): runtime.handle('/frame', {})
        live = Runtime()
        self.addCleanup(live.pipeline.db.close)
        with self.assertRaises(ValueError): live.handle('/replay', {})

    def test_live_adapter_and_inverse_rotation(self):
        class Detector:
            classes = ['water bottle']
            def detect(self, image):
                return dict(image_w=480,image_h=640,detections=[dict(
                    **{'class':'water bottle'},conf=.9,bbox=[100,200,200,300])])
        runtime = Runtime(detector=Detector())
        self.addCleanup(runtime.pipeline.db.close)
        body = dict(image='YWJj', imageRotated=True,portrait=True,sessionID='s',frameID=1,
                    timestamp=1,trackingNormal=True,target='water bottle')
        result = runtime.handle('/frame', body)
        self.assertEqual(result['source'],'live')
        self.assertEqual(result['status'],'found')
        self.assertEqual(result['detections'][0]['bbox'],[200,280,300,380])
        self.assertIn('left', result['message'])
        self.assertEqual(result['distanceMeters'],-1)

if __name__ == '__main__': unittest.main()
