from catcam.util import Node
import cv2
import time
from math import floor
import numpy as np
from queue import Queue
import threading
from catcam.broker import MessageQueueFactory


class OpenCVCameraNode(Node):
    cap: cv2.VideoCapture | None = None

    def __init__(self, name, video_uri, rate=1, log=None):
        super().__init__(name, rate, log)
        self.video_uri = video_uri
        self.drop_count = 0
        self.camera_thread = threading.Thread(
            name=name+'/camera',
            target=self.camera_loop
        )
        self.queue = Queue(30)
        self.message_queue = MessageQueueFactory.get()

    def startup(self, daemon=False):
        self.cap = cv2.VideoCapture(self.video_uri)
        k = 0
        deltas = []
        prev_time = time.perf_counter()
        while self.cap.isOpened() and k < 101:
            ret, frame = self.cap.read()
            if not ret:
                self.logger.error('Could not read frame during startup')
                return

            curr_time = time.perf_counter()
            deltas.append(curr_time - prev_time)
            prev_time = curr_time
            k += 1
        deltas = np.array(deltas)
        std = np.std(deltas)
        mean = np.mean(deltas)
        deltas = deltas[deltas < mean + 3 * std]
        self.camera_rate = round(len(deltas) / np.sum(deltas))
        self.drop = self.camera_rate * self.period
        if abs(self.drop - floor(self.drop)) > 1e-3:
            self.logger.error(
                'Node rate must be an integer multiple of camera rate %.2f',
                self.drop
            )
            return
        self.drop_count = 0
        super().startup(daemon=daemon)
        self.camera_thread.start()

    def shutdown(self):
        super().shutdown()
        self.camera_thread.join()
        self.cap.release()
        self.queue.shutdown()

    def loop_helper(self):
        if self.queue.empty():
            return
        self.message_queue.publish('/camera/raw', self.queue.get())

    def camera_loop(self):
        while self.running:
            if self.drop_count == 0:
                ret, frame = self.cap.read()
                if not ret:
                    self.logger.warn('Error grabbing frame')
                    return
                self.queue.put(frame.tolist())
            else:
                self.cap.grab()

            self.drop_count = (self.drop_count + 1) % self.drop
