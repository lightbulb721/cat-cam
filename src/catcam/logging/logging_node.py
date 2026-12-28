from catcam.util import Node
from catcam.broker import MessageQueueFactory
import json
from queue import Queue


class LoggingNode(Node):
    def __init__(self, name, queues, file_location, rate=1, log=None):
        super().__init__(name, rate, log)
        self.names = queues
        self.queues = []
        self.file_location = file_location
        self.file = None
        self.queue = Queue(16)

    def startup(self, daemon=False):
        self.file = open(self.file_location, 'w')
        message_queue = MessageQueueFactory.get()
        for queue in self.names:
            def callback(q, message):
                self.queue.put((q, message))
            message_queue.subscribe(queue, callback)

        return super().startup(daemon)

    def shutdown(self):
        self.file.close()
        self.queue.shutdown()
        return super().shutdown()

    def loop_helper(self):
        while not self.queue.empty() and self.running:
            queue, message = self.queue.get()
            self.file.write(json.dumps({queue: message}) + '\n')
