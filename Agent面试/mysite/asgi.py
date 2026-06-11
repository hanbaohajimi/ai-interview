"""
ASGI config for mysite project.

It exposes the ASGI callable as a module-level variable named ``application``.

For more information on this file, see
https://docs.djangoproject.com/en/5.1/howto/deployment/asgi/
"""

import os

os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'mysite.settings')
from django.core.asgi import get_asgi_application
from .routing import application as channels_application

# 结合HTTP和WebSocket路由
application = channels_application
