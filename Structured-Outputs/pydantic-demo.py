from typing import Optional
from pydantic import BaseModel, Field


class Student(BaseModel):
    """Simple Pydantic model representing a student.

    Note:
        This example uses ``str`` for the email field to avoid requiring the
        optional ``email-validator`` dependency. If you want strict email
        validation, change the type to ``EmailStr`` and install
        ``pydantic[email]``.
    """

    name: str = "John Doe"
    age: Optional[int] = None
    email: str
    cgpa: float = Field(gt=0, le=10)


new_student = {"age": 27, "email": "abc@gmail.com", "cgpa": 8.5, 'description': 'A decimal value representing the cgpa of student'}

# Example usage: unpack the dict into keyword arguments for the model.
student = Student(**new_student)

student_dict = dict(student)
print(student_dict['age'])

student_json = student.model_dump_json()
print(student_json)

print(student)