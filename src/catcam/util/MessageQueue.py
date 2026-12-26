from abc import ABC, abstractmethod


class MessageQueue(ABC):

    @abstractmethod
    def publish(self, queue, message):
        pass

    @abstractmethod
    def subscribe(self, queue, callback):
        pass
