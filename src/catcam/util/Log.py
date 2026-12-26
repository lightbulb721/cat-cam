import logging


class Logger:
    def __init__(self, name):
        self.logger = logging.Logger(name)

    def log(self, level: int, format: str, *args):
        self.logger.log(level, format, *args)

    def debug(self, format: str, *args):
        self.log(logging.DEBUG, format, *args)

    def info(self, format: str, *args):
        self.log(logging.INFO, format, *args)

    def warn(self, format: str, *args):
        self.log(logging.WARN, format, *args)

    def error(self, format: str, *args):
        self.log(logging.ERROR, format, *args)

    def exception(self, message: str, exception: Exception, *args):
        self.logger.exception(message, *args, exc_info=exception)

    def fatal(self, format, exception, *args):
        self.logger.fatal(format, args, exc_info=exception)
