"""
Utility functions for serializing and deserializing Pydantic models to/from JSON.
This handles the conversion of Pydantic models to dictionaries before JSON serialization,
and converts dictionaries back to Pydantic models after deserialization.
"""
import json
from typing import Any, Optional, Type, TypeVar, List

T = TypeVar('T')


def serialize_to_json(data: Any) -> Optional[str]:
    """
    Serialize Pydantic models, lists of Pydantic models, or dicts to JSON string.
    
    Args:
        data: Can be a Pydantic model, list of Pydantic models, dict, list of dicts, or None
        
    Returns:
        JSON string representation, or None if input is None
    """
    if data is None:
        return None
    
    # If it's a list, convert each item to dict if it's a Pydantic model
    if isinstance(data, list):
        serialized_list = []
        for item in data:
            if hasattr(item, 'model_dump'):  # Pydantic v2
                serialized_list.append(item.model_dump())
            elif hasattr(item, 'dict'):  # Pydantic v1
                serialized_list.append(item.dict())
            else:
                serialized_list.append(item)
        return json.dumps(serialized_list)
    
    # If it's a single Pydantic model, convert to dict
    if hasattr(data, 'model_dump'):  # Pydantic v2
        return json.dumps(data.model_dump())
    elif hasattr(data, 'dict'):  # Pydantic v1
        return json.dumps(data.dict())
    
    # If it's already a dict or other JSON-serializable type, serialize directly
    return json.dumps(data)


def deserialize_from_json(
    json_str: Optional[str],
    model_class: Optional[Type[T]] = None,
    is_list: bool = False
) -> Optional[Any]:
    """
    Deserialize JSON string to Python objects, optionally converting to Pydantic models.
    
    Args:
        json_str: JSON string to deserialize
        model_class: Optional Pydantic model class to convert dicts to
        is_list: If True, expects a list and converts each item to model_class
        
    Returns:
        Deserialized data, optionally converted to Pydantic models
    """
    if not json_str:
        return None
    
    try:
        data = json.loads(json_str)
        
        # If we have a model class and it's a list, convert each item
        if model_class and is_list and isinstance(data, list):
            return [model_class(**item) if isinstance(item, dict) else item for item in data]
        
        # If we have a model class and it's a single dict, convert it
        if model_class and isinstance(data, dict):
            return model_class(**data)
        
        # Otherwise return as-is
        return data
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        # Log error in production
        return None

