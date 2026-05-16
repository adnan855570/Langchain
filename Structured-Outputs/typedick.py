from os import name
from typing import Type, TypedDict

class Person(TypedDict):
    name: str
    age: int


new_person = Person = {
    'name': 'Adnan',
    'age': 28
}

print(new_person)