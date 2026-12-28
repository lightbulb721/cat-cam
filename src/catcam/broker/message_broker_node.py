from catcam.util import Node, MessageQueue
from concurrent.futures import ThreadPoolExecutor
from threading import Lock


class MessageBrokerNode(Node, MessageQueue):
    def __init__(self):
        super().__init__('Message Broker')
        self.pool = ThreadPoolExecutor(4)
        self.lock = Lock()
        self.callbacks = dict()
        self.thread = None

    def startup(self, daemon=False):
        pass

    def shutdown(self):
        self.pool.shutdown()

    def loop_helper(self):
        pass

    def subscribe(self, queue, callback):
        with self.lock:
            if queue in self.callbacks:
                self.callbacks[queue].append(callback)
            else:
                self.callbacks[queue] = [callback]

    def publish(self, queue, message):
        callbacks = []
        with self.lock:
            callbacks = self.callbacks.get(queue, []).copy()
        for callback in callbacks:
            self.pool.submit(callback, queue, message)
