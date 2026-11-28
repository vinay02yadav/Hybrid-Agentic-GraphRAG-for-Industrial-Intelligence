from functools import wraps


def decorator(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        print("inside wrapper function")
        func(*args, **kwargs)
        print("wrapper complete")

    return wrapper


@decorator
def greet(*args, **kwargs):
    print(args, kwargs)
    


# first = decorator(greet)
# first("hello", 1, 3, name="vinay")

greet("hello", 1, 3, name="vinay")
print(greet.__name__)
