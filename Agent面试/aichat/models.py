from django.db import models
from django.contrib.auth.models import User
from django.utils import timezone
import json

# Create your models here.

class InterviewRecord(models.Model):
    """面试记录模型"""
    user = models.ForeignKey(User, on_delete=models.CASCADE, verbose_name='用户')
    session_id = models.CharField(max_length=50, unique=True, verbose_name='会话ID')
    created_at = models.DateTimeField(default=timezone.now, verbose_name='创建时间')
    completed_at = models.DateTimeField(null=True, blank=True, verbose_name='完成时间')
    
    # 面试基本信息
    resume_content = models.TextField(verbose_name='简历内容')
    job_requirements = models.TextField(verbose_name='职位要求')
    total_rounds = models.IntegerField(default=0, verbose_name='总轮次')
    
    # 面试问答记录
    qa_pairs = models.JSONField(default=list, verbose_name='问答对')
    audio_summaries = models.JSONField(default=list, verbose_name='音频摘要')
    video_summaries = models.JSONField(default=list, verbose_name='视频摘要')
    
    # 面试分析结果
    detailed_analysis = models.JSONField(default=dict, verbose_name='详细分析')
    overall_score = models.FloatField(null=True, blank=True, verbose_name='总体评分')
    strengths = models.JSONField(default=list, verbose_name='优势')
    weaknesses = models.JSONField(default=list, verbose_name='不足')
    suggestions = models.JSONField(default=list, verbose_name='建议')
    
    # 状态
    is_completed = models.BooleanField(default=False, verbose_name='是否完成')
    is_interrupted = models.BooleanField(default=False, verbose_name='是否中途退出')
    
    class Meta:
        verbose_name = '面试记录'
        verbose_name_plural = '面试记录'
        ordering = ['-created_at']
    
    def __str__(self):
        return f"{self.user.username} - {self.session_id} ({self.created_at.strftime('%Y-%m-%d %H:%M')})"
    
    @property
    def duration(self):
        """面试时长"""
        if self.completed_at and self.created_at:
            return self.completed_at - self.created_at
        return None
    
    @property
    def duration_minutes(self):
        """面试时长（分钟）"""
        if self.duration:
            return round(self.duration.total_seconds() / 60, 1)
        return 0
