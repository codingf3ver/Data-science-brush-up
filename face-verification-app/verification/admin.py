from django.contrib import admin
from .models import UserProfile, FaceImage, VerificationLog

@admin.register(UserProfile)
class UserProfileAdmin(admin.ModelAdmin):
    list_display = ['user', 'is_face_registered', 'face_id', 'created_at']
    list_filter = ['is_face_registered', 'created_at']
    search_fields = ['user__username', 'user__email', 'face_id']
    readonly_fields = ['created_at', 'updated_at']

@admin.register(FaceImage)
class FaceImageAdmin(admin.ModelAdmin):
    list_display = ['user_profile', 'is_primary', 'uploaded_at']
    list_filter = ['is_primary', 'uploaded_at']
    search_fields = ['user_profile__user__username', 's3_key']
    readonly_fields = ['uploaded_at']

@admin.register(VerificationLog)
class VerificationLogAdmin(admin.ModelAdmin):
    list_display = ['user_profile', 'status', 'confidence', 'similarity', 'timestamp']
    list_filter = ['status', 'timestamp']
    search_fields = ['user_profile__user__username']
    readonly_fields = ['timestamp']
