"""Integration contracts with a deterministic encoder; NOT an ML accuracy test."""
import base64
from io import BytesIO
from pathlib import Path
import tempfile
import unittest
try:
    import numpy as np
    from PIL import Image
    from personal_recognition.sigaida_personal.store import ItemStore
    HAS_IMAGES = True
except ImportError:
    HAS_IMAGES = False
from integration.server import Recognition, Runtime

@unittest.skipUnless(HAS_IMAGES, 'Install numpy and pillow for recognition adapter tests')
class RecognitionTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = str(Path(self.folder.name)/'items.db')
        self.rec = Recognition.__new__(Recognition)
        self.rec.store = ItemStore(self.path)
        self.addCleanup(self.rec.store.con.close)
        self.rec.model = 'test-colors'
        class Encoder:
            def embed_images(self, images):
                vectors = np.array([np.asarray(im).mean(axis=(0,1)) for im in images], dtype=np.float32)
                return vectors / np.linalg.norm(vectors,axis=1,keepdims=True)
        self.rec.embedder = Encoder()
        self.image = Image.new('RGB',(200,100),'black')
        self.image.paste('red',(10,10,80,90)); self.image.paste('blue',(120,10,190,90))
        data=BytesIO(); self.image.save(data,format='PNG'); self.data=data.getvalue()
        self.detections=[{'class':'keys','conf':.9,'bbox':[10,10,80,90]},
                         {'class':'keys','conf':.8,'bbox':[120,10,190,90]}]

    def test_enrollment_persistence_match_and_rejection(self):
        self.rec.enroll(self.data,self.detections[:1],'my keys','keys')
        self.assertEqual(self.rec.identify(self.data,self.detections,'my keys'),('keys',0))
        self.assertEqual(self.rec.identify(self.data,self.detections[1:],'my keys'),('keys',-1))
        self.assertEqual(self.rec.identify(self.data,[],'my keys'),('keys',-1))
        reopened=ItemStore(self.path)
        try: self.assertEqual(reopened.names(),['my keys'])
        finally: reopened.con.close()

    def test_multiple_views_ambiguous_enrollment_and_negative(self):
        with self.assertRaises(ValueError):
            self.rec.enroll(self.data,self.detections,'my keys','keys')
        for _ in range(2): self.rec.enroll(self.data,self.detections[:1],'my keys','keys')
        item=self.rec.store.get('my keys',self.rec.model)
        self.assertEqual(len(item.vectors),2)
        self.rec.store.add_vectors(item.item_id,item.vectors,self.rec.model,'not_mine')
        self.assertEqual(self.rec.identify(self.data,self.detections,'my keys'),('keys',-1))

    def test_runtime_personal_rejection_never_falls_back_to_category(self):
        self.rec.enroll(self.data,self.detections[:1],'my keys','keys')
        class Detector:
            classes=['keys']
            def detect(inner,image):
                return dict(image_w=200,image_h=100,detections=self.detections[1:])
        runtime=Runtime(detector=Detector(),recognition=self.rec)
        self.addCleanup(runtime.pipeline.db.close)
        result=runtime.handle('/frame',dict(image=base64.b64encode(self.data).decode(),target='keys',
                             personalName='my keys',sessionID='s',frameID=1,timestamp=1,trackingNormal=True))
        self.assertEqual(result['status'],'searching')
        self.assertIn('my keys',result['message'])
