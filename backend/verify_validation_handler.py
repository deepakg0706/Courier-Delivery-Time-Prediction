from fastapi.exceptions import RequestValidationError
from app.main import app

assert RequestValidationError in app.exception_handlers

handler = app.exception_handlers[RequestValidationError]

print("Custom validation handler:", handler.__name__)
print("Handler registration: PASSED")
