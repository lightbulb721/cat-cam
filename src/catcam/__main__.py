from catcam.camera import OpenCVCameraNode
import time

node = OpenCVCameraNode('Front Camera', 1, rate=30)

node.startup()
time.sleep(1)
node.shutdown()
