import os
import dashscope
from pathlib import Path
from datetime import datetime
import logging
import requests
import time
from dotenv import load_dotenv

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 加载环境变量
load_dotenv()

class TTSService:
    """文本转语音服务类"""
    
    def __init__(self, model="qwen-tts"):
        """
        初始化TTS服务
        
        Args:
            model (str): 使用的模型名称，默认为qwen-tts
        """
        self.model = model
        self.api_key = os.getenv("DASHSCOPE_API_KEY")
        
        if not self.api_key:
            raise ValueError("未找到DASHSCOPE_API_KEY环境变量，请在.env文件中配置")
        
        # 创建临时文件夹 - 使用媒体目录
        try:
            from django.conf import settings
            self.temp_dir = Path(settings.MEDIA_ROOT) / "temp_audio"
        except ImportError:
            # 如果Django未初始化，使用相对路径
            self.temp_dir = Path(__file__).parent.parent.parent / "media" / "temp_audio"
        
        self.temp_dir.mkdir(exist_ok=True, parents=True)
        logger.info(f"TTS临时文件夹: {self.temp_dir}")
        logger.info(f"TTS临时文件夹绝对路径: {self.temp_dir.absolute()}")
    
    def text_to_speech(self, text, voice="Cherry", output_filename=None):
        """
        将文本转换为语音
        
        Args:
            text (str): 要转换的文本
            voice (str): 语音类型，默认为Cherry
            output_filename (str): 输出文件名，如果不指定则自动生成
            
        Returns:
            str: 生成的音频文件路径，如果失败返回None
        """
        try:
            logger.info(f"开始文本转语音: {text[:50]}...")
            
            # 检查文本是否为空
            if not text.strip():
                logger.warning("文本为空，跳过转换")
                return None
            
            # 生成输出文件名
            if not output_filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_filename = f"tts_{timestamp}.wav"
            
            output_path = self.temp_dir / output_filename
            
            # 调用DashScope TTS API
            response = dashscope.audio.qwen_tts.SpeechSynthesizer.call(
                model=self.model,
                api_key=self.api_key,
                text=text,
                voice=voice,
            )
            
            logger.info(f"TTS API响应: {response}")
            
            # 检查响应格式 - 根据官方文档的响应格式
            if hasattr(response, 'output') and response.output:
                audio_info = response.output.get('audio', {})
                audio_url = audio_info.get('url')
                
                if audio_url:
                    # 从URL下载音频文件
                    logger.info(f"从URL下载音频: {audio_url}")
                    audio_response = requests.get(audio_url)
                    
                    if audio_response.status_code == 200:
                        # 保存音频文件
                        with open(output_path, 'wb') as f:
                            f.write(audio_response.content)
                        
                        logger.info(f"文本转语音成功: {output_path}")
                        return str(output_path)
                    else:
                        logger.error(f"下载音频文件失败: {audio_response.status_code}")
                        return None
                else:
                    logger.error("响应中没有找到音频URL")
                    return None
            else:
                logger.error(f"TTS API调用失败: {response}")
                return None
                
        except Exception as e:
            logger.error(f"文本转语音异常: {e}")
            return None
    
    def text_to_speech_with_timing(self, text, voice="Cherry", output_filename=None):
        """
        将文本转换为语音（带时间统计）
        
        Args:
            text (str): 要转换的文本
            voice (str): 语音类型，默认为Cherry
            output_filename (str): 输出文件名，如果不指定则自动生成
            
        Returns:
            dict: 包含结果和性能统计的字典
        """
        start_time = time.time()
        
        try:
            logger.info(f"开始文本转语音（带时间统计）: {text[:50]}...")
            
            # 检查文本是否为空
            if not text.strip():
                logger.warning("文本为空，跳过转换")
                return {
                    'success': False,
                    'error': '文本为空',
                    'total_time': time.time() - start_time,
                    'api_time': 0,
                    'download_time': 0,
                    'file_path': None
                }
            
            # 生成输出文件名
            if not output_filename:
                timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                output_filename = f"tts_{timestamp}.wav"
            
            output_path = self.temp_dir / output_filename
            
            # 记录API调用开始时间
            api_start_time = time.time()
            
            # 调用DashScope TTS API
            response = dashscope.audio.qwen_tts.SpeechSynthesizer.call(
                model=self.model,
                api_key=self.api_key,
                text=text,
                voice=voice,
            )
            
            # 记录API调用结束时间
            api_time = time.time() - api_start_time
            logger.info(f"TTS API调用完成，耗时: {api_time:.2f}秒")
            
            # 检查响应格式
            if hasattr(response, 'output') and response.output:
                audio_info = response.output.get('audio', {})
                audio_url = audio_info.get('url')
                
                if audio_url:
                    # 记录下载开始时间
                    download_start_time = time.time()
                    
                    # 从URL下载音频文件
                    logger.info(f"从URL下载音频: {audio_url}")
                    audio_response = requests.get(audio_url)
                    
                    # 记录下载结束时间
                    download_time = time.time() - download_start_time
                    logger.info(f"音频下载完成，耗时: {download_time:.2f}秒")
                    
                    if audio_response.status_code == 200:
                        # 保存音频文件
                        with open(output_path, 'wb') as f:
                            f.write(audio_response.content)
                        
                        total_time = time.time() - start_time
                        logger.info(f"文本转语音成功，总耗时: {total_time:.2f}秒")
                        
                        return {
                            'success': True,
                            'file_path': str(output_path),
                            'total_time': total_time,
                            'api_time': api_time,
                            'download_time': download_time,
                            'text_length': len(text),
                            'audio_size': len(audio_response.content)
                        }
                    else:
                        total_time = time.time() - start_time
                        logger.error(f"下载音频文件失败: {audio_response.status_code}")
                        return {
                            'success': False,
                            'error': f'下载失败: {audio_response.status_code}',
                            'total_time': total_time,
                            'api_time': api_time,
                            'download_time': download_time,
                            'file_path': None
                        }
                else:
                    total_time = time.time() - start_time
                    logger.error("响应中没有找到音频URL")
                    return {
                        'success': False,
                        'error': '响应中没有找到音频URL',
                        'total_time': total_time,
                        'api_time': api_time,
                        'download_time': 0,
                        'file_path': None
                    }
            else:
                total_time = time.time() - start_time
                logger.error(f"TTS API调用失败: {response}")
                return {
                    'success': False,
                    'error': f'API调用失败: {response}',
                    'total_time': total_time,
                    'api_time': api_time,
                    'download_time': 0,
                    'file_path': None
                }
                
        except Exception as e:
            total_time = time.time() - start_time
            logger.error(f"文本转语音异常: {e}")
            return {
                'success': False,
                'error': str(e),
                'total_time': total_time,
                'api_time': 0,
                'download_time': 0,
                'file_path': None
            }
    
    def performance_test(self, texts, voice="Cherry", iterations=3):
        """
        性能测试 - 测试多个文本的转换性能
        
        Args:
            texts (list): 要测试的文本列表
            voice (str): 语音类型
            iterations (int): 每个文本的测试次数
            
        Returns:
            dict: 性能测试结果
        """
        logger.info(f"开始性能测试，文本数量: {len(texts)}，每个文本测试次数: {iterations}")
        
        results = []
        total_start_time = time.time()
        
        for i, text in enumerate(texts):
            text_results = []
            logger.info(f"测试文本 {i+1}/{len(texts)}: {text[:30]}...")
            
            for j in range(iterations):
                logger.info(f"  第 {j+1}/{iterations} 次测试")
                result = self.text_to_speech_with_timing(text, voice)
                text_results.append(result)
                
                # 避免API调用过于频繁
                if j < iterations - 1:
                    time.sleep(1)
            
            # 计算该文本的统计信息
            successful_results = [r for r in text_results if r['success']]
            if successful_results:
                avg_total_time = sum(r['total_time'] for r in successful_results) / len(successful_results)
                avg_api_time = sum(r['api_time'] for r in successful_results) / len(successful_results)
                avg_download_time = sum(r['download_time'] for r in successful_results) / len(successful_results)
                success_rate = len(successful_results) / len(text_results)
            else:
                avg_total_time = avg_api_time = avg_download_time = 0
                success_rate = 0
            
            results.append({
                'text': text,
                'text_length': len(text),
                'iterations': iterations,
                'success_rate': success_rate,
                'avg_total_time': avg_total_time,
                'avg_api_time': avg_api_time,
                'avg_download_time': avg_download_time,
                'detailed_results': text_results
            })
        
        total_time = time.time() - total_start_time
        
        # 计算总体统计
        all_successful = [r for text_result in results for r in text_result['detailed_results'] if r['success']]
        if all_successful:
            overall_avg_total_time = sum(r['total_time'] for r in all_successful) / len(all_successful)
            overall_avg_api_time = sum(r['api_time'] for r in all_successful) / len(all_successful)
            overall_avg_download_time = sum(r['download_time'] for r in all_successful) / len(all_successful)
        else:
            overall_avg_total_time = overall_avg_api_time = overall_avg_download_time = 0
        
        return {
            'total_test_time': total_time,
            'total_texts': len(texts),
            'total_iterations': len(texts) * iterations,
            'overall_avg_total_time': overall_avg_total_time,
            'overall_avg_api_time': overall_avg_api_time,
            'overall_avg_download_time': overall_avg_download_time,
            'text_results': results
        }
    
    def batch_text_to_speech(self, texts, voice="Cherry"):
        """
        批量文本转语音
        
        Args:
            texts (list): 文本列表
            voice (str): 语音类型
            
        Returns:
            list: 生成的音频文件路径列表
        """
        results = []
        for i, text in enumerate(texts):
            output_filename = f"tts_batch_{i+1}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.wav"
            result = self.text_to_speech(text, voice, output_filename)
            results.append(result)
        return results
    
    def cleanup_temp_files(self, older_than_hours=24):
        """
        清理临时文件
        
        Args:
            older_than_hours (int): 删除多少小时前的文件
        """
        try:
            from datetime import timedelta
            cutoff_time = datetime.now() - timedelta(hours=older_than_hours)
            
            count = 0
            for file_path in self.temp_dir.glob("*.wav"):
                if file_path.stat().st_mtime < cutoff_time.timestamp():
                    file_path.unlink()
                    count += 1
            
            logger.info(f"清理了 {count} 个临时音频文件")
            
        except Exception as e:
            logger.error(f"清理临时文件失败: {e}")
    
    def get_available_voices(self):
        """
        获取可用的语音类型列表
        
        Returns:
            list: 可用语音类型列表
        """
        return [
            "Cherry",      # 默认语音
            "Serena",      # 女声
            "Ethan",       # 男声
            "Chelsie",     # 女声
            "Dylan",       # 男声（新版本支持）
            "Jada",        # 女声（新版本支持）
            "Sunny",       # 女声（新版本支持）
        ]
    
    def get_temp_dir_info(self):
        """
        获取临时文件夹信息
        
        Returns:
            dict: 临时文件夹信息
        """
        try:
            files = list(self.temp_dir.glob("*.wav"))
            total_size = sum(f.stat().st_size for f in files)
            
            return {
                "temp_dir": str(self.temp_dir),
                "file_count": len(files),
                "total_size_mb": round(total_size / (1024 * 1024), 2),
                "files": [f.name for f in files]
            }
        except Exception as e:
            logger.error(f"获取临时文件夹信息失败: {e}")
            return None


def main():
    """测试函数"""
    try:
        # 创建TTS服务实例
        tts = TTSService()
        
        # 测试文本
        test_text = "你好，这是一个文本转语音的测试。欢迎使用TalentScope！"
        
        print("=== 文本转语音测试 ===")
        print(f"测试文本: {test_text}")
        print(f"临时文件夹: {tts.temp_dir}")
        
        # 执行文本转语音（带时间统计）
        result = tts.text_to_speech_with_timing(test_text)
        
        if result['success']:
            print(f"✅ 转换成功: {result['file_path']}")
            print(f"⏱️ 总耗时: {result['total_time']:.2f}秒")
            print(f"🔗 API调用耗时: {result['api_time']:.2f}秒")
            print(f"⬇️ 下载耗时: {result['download_time']:.2f}秒")
            print(f"📝 文本长度: {result['text_length']}字符")
            print(f"🎵 音频大小: {result['audio_size']}字节")
            
            # 显示临时文件夹信息
            info = tts.get_temp_dir_info()
            if info:
                print(f"📁 临时文件夹信息:")
                print(f"   文件数量: {info['file_count']}")
                print(f"   总大小: {info['total_size_mb']} MB")
                print(f"   文件列表: {info['files']}")
        else:
            print(f"❌ 转换失败: {result['error']}")
            print(f"⏱️ 总耗时: {result['total_time']:.2f}秒")
            
    except Exception as e:
        print(f"❌ 测试失败: {e}")


if __name__ == "__main__":
    main()
