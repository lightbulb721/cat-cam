from .message_broker_node import MessageBrokerNode
from catcam.util import MessageQueue


class MessageQueueFactory:
    __instance = None

    @staticmethod
    def configure():
        MessageQueueFactory.__instance = MessageBrokerNode()

    @staticmethod
    def get() -> MessageQueue:
        if MessageQueueFactory.__instance is None:
            MessageQueueFactory.configure()
        return MessageQueueFactory.__instance
