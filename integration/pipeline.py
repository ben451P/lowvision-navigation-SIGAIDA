"""Detection -> hazard priority -> measured localization -> session-scoped memory.

Only depth measurements produce meters. Replay injects detections, not final guidance.
Matrices are column-major ARKit values; image coordinates are native camera pixels.
"""
import math
import sqlite3
import statistics
from hazard.hazard_filter import find_hazards

ALIASES = {'water bottle': 'bottle', 'dining table': 'table', 'sofa': 'couch'}

def canonical(name):
    name = name.strip().lower()
    return ALIASES.get(name, name)

def finite(values):
    return all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in values)

def validate(frame):
    w, h = frame['image_w'], frame['image_h']
    if not finite([w, h]) or not 0 < w <= 8192 or not 0 < h <= 8192:
        raise ValueError('Invalid image dimensions')
    if not isinstance(frame.get('sessionID'), str) or not frame['sessionID']:
        raise ValueError('Missing session ID')
    if not finite([frame.get('timestamp')]) or not isinstance(frame.get('frameID'), int):
        raise ValueError('Invalid frame identity')
    for d in frame['detections']:
        box = d['bbox']
        if (not isinstance(d['class'], str) or len(box) != 4 or not finite(box + [d['conf']])
                or not 0 <= d['conf'] <= 1 or not 0 <= box[0] < box[2] <= w
                or not 0 <= box[1] < box[3] <= h):
            raise ValueError('Invalid detection')
    for key, length in [('cameraToWorld', 16), ('intrinsics', 9)]:
        if key in frame and (len(frame[key]) != length or not finite(frame[key])):
            raise ValueError('Invalid camera calibration')
    if 'intrinsics' in frame and (frame['intrinsics'][0] <= 0 or frame['intrinsics'][4] <= 0):
        raise ValueError('Invalid focal length')
    depth = frame.get('depth')
    if depth:
        dw, dh = depth['width'], depth['height']
        if not isinstance(dw, int) or not isinstance(dh, int) or dw <= 0 or dh <= 0 or not 0 < dw * dh <= 100000:
            raise ValueError('Invalid depth size')
        if len(depth['values']) != dw * dh or len(depth['confidence']) != dw * dh:
            raise ValueError('Invalid depth plane')

def measured_depth(frame, box):
    depth = frame.get('depth')
    if not depth:
        return None
    w, h = depth['width'], depth['height']
    cx = min(w-1, int((box[0]+box[2])/2 * w/frame['image_w']))
    cy = min(h-1, int((box[1]+box[3])/2 * h/frame['image_h']))
    samples = []
    for y in range(max(0, cy-1), min(h, cy+2)):
        for x in range(max(0, cx-1), min(w, cx+2)):
            i = y*w+x
            z = depth['values'][i]
            if finite([z]) and 0.1 <= z <= 10 and depth['confidence'][i] == 2:
                samples.append(z)
    return statistics.median(samples) if len(samples) >= 3 else None

def world_point(frame, box, z):
    if z is None or 'intrinsics' not in frame or 'cameraToWorld' not in frame:
        return None
    k, m = frame['intrinsics'], frame['cameraToWorld']
    u, v = (box[0]+box[2])/2, (box[1]+box[3])/2
    # Camera image: right/down/forward. ARKit camera: right/up/backward.
    p = [(u-k[6])*z/k[0], -(v-k[7])*z/k[4], -z]
    return [sum(m[c*4+r]*p[c] for c in range(3))+m[12+r] for r in range(3)]

def displayed_box(frame, box):
    if frame.get('portrait'):
        # Native image rotated clockwise for the portrait phone interface.
        return [frame['image_h']-box[3], box[0], frame['image_h']-box[1], box[2]]
    return box

class Pipeline:
    def __init__(self, db=':memory:'):
        self.db = sqlite3.connect(db)
        self.db.execute('CREATE TABLE IF NOT EXISTS locations(session TEXT, target TEXT, x REAL, y REAL, z REAL, seen REAL, PRIMARY KEY(session,target))')
        self.last = {}

    def process(self, frame, target, classes, selected=None, identity=None):
        validate(frame)
        target = canonical(target)
        memory_key = ('personal:' + identity) if identity else ('category:' + target)
        if not target:
            raise ValueError('Enter a target')
        result = dict(sessionID=frame['sessionID'], frameID=frame['frameID'],
                      status='searching', message=f'Searching for {target}.', distanceMeters=-1,
                      hazards=[], detections=frame['detections'], source=frame.get('source', 'live'))
        def finish(status, message, distance=-1):
            result.update(status=status, message=message, distanceMeters=distance)
            if result['source'] == 'replay':
                result['message'] = 'Replay: ' + result['message']
            return result
        if not frame.get('trackingNormal', False):
            return finish('unavailable', 'Tracking unavailable. Guidance paused.')
        session, stamp = frame['sessionID'], frame['timestamp']
        if stamp <= self.last.get(session, -1):
            return finish('unavailable', 'Out-of-order frame. Guidance paused.')
        self.last[session] = stamp
        # Bound session bookkeeping; positions always remain keyed by session.
        if len(self.last) > 32:
            del self.last[next(iter(self.last))]
        w, h = frame['image_w'], frame['image_h']
        if frame.get('portrait'):
            w, h = h, w
        adapted = []
        for d in frame['detections']:
            adapted.append(dict(d, **{'class': 'dining table' if canonical(d['class']) == 'table' else d['class'],
                                     'bbox': displayed_box(frame, d['bbox']),
                                     'depth_m': measured_depth(frame, d['bbox'])}))
        hazards = find_hazards(dict(image_w=w, image_h=h, detections=adapted))['hazards']
        result['hazards'] = hazards
        candidates = [(i, d) for i, d in enumerate(frame['detections'])
                      if d['conf'] >= .25 and canonical(d['class']) == target]
        if selected is not None:
            # Personal recognition passes the accepted original detection index;
            # -1 is an explicit rejection, never a category-level fallback.
            candidates = [(i, d) for i, d in candidates if i == selected]
        best = max(candidates, key=lambda pair: pair[1]['conf'], default=None)
        distance = -1
        if best:
            d = best[1]
            z = measured_depth(frame, d['bbox'])
            point = world_point(frame, d['bbox'], z)
            if point:
                m = frame['cameraToWorld']
                distance = math.dist(point, m[12:15])
                self.db.execute('INSERT OR REPLACE INTO locations VALUES (?,?,?,?,?,?)',
                                (session, memory_key, *point, stamp))
                self.db.commit()
        if hazards and hazards[0]['in_path'] and hazards[0]['proximity'] == 'near':
            hz = hazards[0]
            qualifier = 'estimated nearby' if hz['distance_m'] is None else 'nearby'
            return finish('hazard', f"Caution: {hz['class']} {hz['direction']}, {qualifier}. Pause and check your surroundings.")
        if target not in [canonical(c) for c in classes]:
            return finish('unavailable', f'Target {target} is not in the loaded detector vocabulary.')
        if best:
            box = displayed_box(frame, best[1]['bbox'])
            cx = (box[0]+box[2])/2/w
            direction = 'left' if cx < 1/3 else 'right' if cx > 2/3 else 'ahead'
            detail = 'distance unavailable' if distance < 0 else f'about {distance:.1f} meters away'
            return finish('found', f'{target} detected {direction}, {detail}.', distance)
        remembered = self.db.execute('SELECT seen FROM locations WHERE session=? AND target=?', (session, memory_key)).fetchone()
        if remembered and 0 <= stamp-remembered[0] <= 30:
            return finish('searching', f'{target} was seen {stamp-remembered[0]:.0f} seconds ago in this session; scan again to confirm.')
        return finish('searching', result['message'])

REPLAY_CLASSES = ['bottle', 'chair', 'table', 'person', 'keys']

def replay_frame(step, session, frame_id, timestamp):
    # Synthetic camera measurements, clearly marked and isolated from live input.
    detections = [[], [{'class':'bottle','conf':.9,'bbox':[40,120,130,300]}],
                  [{'class':'bottle','conf':.95,'bbox':[270,100,370,330]}],
                  [{'class':'chair','conf':.85,'bbox':[190,180,450,470]}], []][step % 5]
    return dict(image_w=640, image_h=480, sessionID=session, frameID=frame_id,
                timestamp=timestamp, trackingNormal=True, source='replay', detections=detections,
                intrinsics=[500,0,0,0,500,0,320,240,1],
                cameraToWorld=[1,0,0,0,0,1,0,0,0,0,1,0,0,0,0,1],
                depth=dict(width=8,height=6,values=[3.0 if step % 5 == 1 else .8]*48,confidence=[2]*48))
