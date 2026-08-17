from django.urls import path, include
from rest_framework.routers import DefaultRouter
from .views import UserProfileViewSet, register_user, login_user, index

router = DefaultRouter()
router.register(r'profile', UserProfileViewSet, basename='profile')

urlpatterns = [
    path('', include(router.urls)),
    path('register/', register_user, name='register'),
    path('login/', login_user, name='login'),
]
