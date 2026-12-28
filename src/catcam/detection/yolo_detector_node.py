from ultralytics import YOLO
from catcam.util import Node
from catcam.broker import MessageQueueFactory
from queue import Queue
import numpy as np


class YoloDetectorNode(Node):
    def __init__(self, name, rate=1, log=None):
        super().__init__(name, rate, log)
        self.message_queue = None

    def startup(self, daemon=False):
        self.model = YOLO("yolo26n.pt")
        self.message_queue = MessageQueueFactory.get()
        self.message_queue.subscribe('/camera/raw', self.detect)
        self.queue = Queue(10)
        super().startup(daemon=daemon)

    def detect(self, queue, frame):
        if not self.running:
            return
        self.queue.put(frame)

    def shutdown(self):
        self.running = False

    def loop_helper(self):
        if self.queue.empty():
            return

        frame = self.queue.get()
        results = list(self.model(np.array(frame), stream=True))[0]
        for r in results.boxes:
            detection = {
                'class': int(r.cls[0]),
                'label': str(results.names[int(r.cls)]),
                'confidence': float(r.conf[0]),
                'x1': float(r.xyxy[0, 0]),
                'y1': float(r.xyxy[0, 1]),
                'x2': float(r.xyxy[0, 2]),
                'y2': float(r.xyxy[0, 3])
            }
            self.message_queue.publish('/camera/detection', detection)
