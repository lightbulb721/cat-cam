from catcam.camera import OpenCVCameraNode
from catcam.logging import LoggingNode
from catcam.broker import MessageQueueFactory
import time

MessageQueueFactory.configure()

node = OpenCVCameraNode('Front Camera', 1, rate=5)
logging = LoggingNode('Logging', ['/camera/raw'], 'log.json', rate=2)

node.startup()
logging.startup()
time.sleep(1)
node.shutdown()
logging.shutdown()
