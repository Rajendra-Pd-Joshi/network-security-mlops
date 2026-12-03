import sys
from networksecurity.exception.exception import NetworkSecurityException
from networksecurity.logging.logger import logging

try:
    logging.info("Entered the try block")
    a = 1 / 0
except Exception as e:
    raise NetworkSecurityException(e, sys)