import json
import os
from pathlib import Path
import select
import socket
import subprocess
import sys
import unittest
from urllib.request import Request, urlopen
from urllib.error import HTTPError

class HTTPTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            cls.port = sock.getsockname()[1]
        cls.proc = subprocess.Popen([sys.executable, '-u', '-m', 'integration.server', '--replay',
                                     '--port', str(cls.port)], cwd=Path(__file__).resolve().parents[2],
                                    env=dict(os.environ, SIGAIDA_TOKEN='test-token'),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if not select.select([cls.proc.stdout], [], [], 10)[0]:
            cls.proc.kill()
            raise RuntimeError('Companion failed to start')
        if 'ready' not in cls.proc.stdout.readline():
            cls.proc.kill()
            raise RuntimeError(cls.proc.stderr.read())

    @classmethod
    def tearDownClass(cls):
        cls.proc.terminate(); cls.proc.wait(timeout=5)
        cls.proc.stdout.close(); cls.proc.stderr.close()

    def request(self, path, body=None, token='test-token'):
        request = Request(f'http://127.0.0.1:{self.port}{path}',
                          data=None if body is None else json.dumps(body).encode(),
                          headers={'Authorization':'Bearer '+token,'Content-Type':'application/json'})
        with urlopen(request,timeout=5) as response:
            return json.load(response)

    def test_pairing_required(self):
        with self.assertRaises(HTTPError) as error:
            self.request('/health',token='wrong')
        self.assertEqual(error.exception.code,401)
        error.exception.close()

    def test_health_and_complete_replay(self):
        self.assertEqual(self.request('/health')['mode'],'replay')
        statuses=[]
        for step in range(5):
            result=self.request('/replay',dict(sessionID='network-test',frameID=step+1,step=step,target='water bottle'))
            statuses.append(result['status'])
            self.assertEqual(result['sessionID'],'network-test')
            self.assertEqual(result['frameID'],step+1)
            self.assertEqual(result['source'],'replay')
        self.assertEqual(statuses,['searching','found','found','hazard','searching'])

    def test_camera_rejected_in_replay(self):
        with self.assertRaises(HTTPError) as error:
            self.request('/frame',dict(image=''))
        self.assertEqual(error.exception.code,400)
        error.exception.close()

if __name__ == '__main__': unittest.main()
