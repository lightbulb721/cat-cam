from catcam.camera import OpenCVCameraNode
from catcam.logging import LoggingNode
from catcam.broker import MessageQueueFactory
from catcam.detection import YoloDetectorNode
import time
import logging

logging.basicConfig(level=logging.DEBUG)

MessageQueueFactory.configure()

node = OpenCVCameraNode('Front Camera', 1, rate=.5)
logging = LoggingNode(
    'Logging', ['/camera/raw', '/camera/detection'], 'log.json', rate=2)
detector = YoloDetectorNode('Yolo', rate=.5)

node.startup()
logging.startup()
detector.startup()
time.sleep(60)
node.shutdown()
detector.shutdown()
logging.shutdown()
