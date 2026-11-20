from abc import ABC, abstractmethod
import threading
import time
from .Log import Logger


class Node(ABC):
    def __init__(self, name, rate=1, log=None):
        self.name = name
        self.period = 1 / rate
        self.running = False
        self.thread = threading.Thread(target=self.loop, name=name)
        self.logger = log if log is not None else Logger(name)

    def startup(self, daemon=False):
        self.thread.daemon = daemon
        self.running = True
        self.thread.start()

    def shutdown(self):
        self.running = False
        self.thread.join()

    def loop(self):
        try:
            next_time = time.perf_counter()
            while self.running:
                try:
                    self.loop_helper()
                    next_time += self.period
                    sleep_time = next_time - time.perf_counter()
                    if sleep_time > 0:
                        time.sleep(sleep_time)
                    else:
                        self.logger.warn(
                            'execution time longer than expected by {:.2f}', -sleep_time)
                except KeyboardInterrupt:
                    self.running = False
                    break
                except Exception as e:
                    self.logger.exception('Error encountered in main loop', e)
        except Exception as e:
            self.logger.fatal('Fatal Error in loop', e)

    @abstractmethod
    def loop_helper(self):
        pass
