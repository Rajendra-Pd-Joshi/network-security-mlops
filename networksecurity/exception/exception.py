import sys

from networksecurity.logging.logger import logging


class NetworkSecurityException(Exception):
    def __init__(self, error_message, error_details):
        super().__init__(error_message)
        self.error_message = error_message

        _, _, exc_tb = error_details.exc_info()

        if exc_tb is None:
            self.file_name = "unknown"
            self.lineno = -1
        else:
            while exc_tb.tb_next is not None:
                exc_tb = exc_tb.tb_next
            self.file_name = exc_tb.tb_frame.f_code.co_filename
            self.lineno = exc_tb.tb_lineno

    def __str__(self):
        return "Error occurred in python script [{0}] at line number [{1}] with error message [{2}]".format(
            self.file_name, self.lineno, str(self.error_message)
        )

