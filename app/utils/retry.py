import time
from typing import Callable, Optional, Tuple, TypeVar

T = TypeVar("T")


def retry_with_exponential_backoff(
    func: Callable[[], T],
    delays: Optional[Tuple[int, ...]] = None,
    exceptions: Tuple[type[Exception], ...] = (Exception,),
) -> T:
    """Retry a callable with exponential backoff using 2, 4, 6 seconds by default."""
    delays = delays or (2, 4, 6)
    last_error: Optional[Exception] = None

    for attempt, delay in enumerate(delays, start=1):
        try:
            return func()
        except exceptions as exc:
            last_error = exc
            if attempt >= len(delays):
                break
            time.sleep(delay)

    if last_error is not None:
        raise last_error
    raise RuntimeError("Retry operation failed without an exception")
