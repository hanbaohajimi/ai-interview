// audio-processor.js
// 音频处理工具类

class AudioProcessor {
    constructor() {
        this.audioContext = null;
        this.mediaRecorder = null;
        this.audioChunks = [];
        this.isRecording = false;
    }

    // 初始化音频上下文
    async initAudioContext() {
        try {
            this.audioContext = new (window.AudioContext || window.webkitAudioContext)();
            return true;
        } catch (error) {
            console.error('初始化音频上下文失败:', error);
            return false;
        }
    }

    // 获取音频流
    async getAudioStream(constraints = {}) {
        try {
            const stream = await navigator.mediaDevices.getUserMedia({
                audio: constraints,
                video: false
            });
            return stream;
        } catch (error) {
            console.error('获取音频流失败:', error);
            throw error;
        }
    }

    // 开始录制音频
    async startRecording(constraints = {}) {
        if (this.isRecording) {
            throw new Error('已经在录制中');
        }

        try {
            const stream = await this.getAudioStream(constraints);
            this.mediaRecorder = new MediaRecorder(stream);
            this.audioChunks = [];
            this.isRecording = true;

            this.mediaRecorder.ondataavailable = (event) => {
                if (event.data.size > 0) {
                    this.audioChunks.push(event.data);
                }
            };

            this.mediaRecorder.start(5000); // 每5秒生成一个数据块
            return true;
        } catch (error) {
            console.error('开始录制失败:', error);
            throw error;
        }
    }

    // 停止录制
    stopRecording() {
        if (!this.isRecording || !this.mediaRecorder) {
            throw new Error('没有正在进行的录制');
        }

        return new Promise((resolve, reject) => {
            this.mediaRecorder.onstop = () => {
                const audioBlob = new Blob(this.audioChunks, { type: 'audio/wav' });
                this.isRecording = false;
                this.audioChunks = [];
                
                // 停止所有轨道
                if (this.mediaRecorder.stream) {
                    this.mediaRecorder.stream.getTracks().forEach(track => track.stop());
                }
                
                resolve(audioBlob);
            };

            this.mediaRecorder.onerror = (error) => {
                reject(error);
            };

            this.mediaRecorder.stop();
        });
    }

    // 分析音频数据
    async analyzeAudio(audioBlob) {
        try {
            const arrayBuffer = await audioBlob.arrayBuffer();
            const audioBuffer = await this.audioContext.decodeAudioData(arrayBuffer);
            
            // 获取音频数据
            const channelData = audioBuffer.getChannelData(0);
            const sampleRate = audioBuffer.sampleRate;
            
            // 计算音量
            const volume = this.calculateVolume(channelData);
            
            // 计算频谱
            const spectrum = this.calculateSpectrum(channelData, sampleRate);
            
            return {
                volume: volume,
                spectrum: spectrum,
                duration: audioBuffer.duration,
                sampleRate: sampleRate
            };
        } catch (error) {
            console.error('音频分析失败:', error);
            throw error;
        }
    }

    // 计算音量
    calculateVolume(channelData) {
        let sum = 0;
        for (let i = 0; i < channelData.length; i++) {
            sum += channelData[i] * channelData[i];
        }
        const rms = Math.sqrt(sum / channelData.length);
        return rms;
    }

    // 计算频谱
    calculateSpectrum(channelData, sampleRate) {
        // 简单的FFT实现（这里使用简化版本）
        const fftSize = 2048;
        const spectrum = new Array(fftSize / 2);
        
        for (let i = 0; i < fftSize / 2; i++) {
            let sum = 0;
            for (let j = 0; j < fftSize; j++) {
                if (j < channelData.length) {
                    sum += channelData[j] * Math.cos(2 * Math.PI * i * j / fftSize);
                }
            }
            spectrum[i] = Math.abs(sum);
        }
        
        return spectrum;
    }

    // 创建音频可视化
    createVisualization(audioElement, canvasElement) {
        if (!this.audioContext) {
            console.error('音频上下文未初始化');
            return;
        }

        const analyser = this.audioContext.createAnalyser();
        const source = this.audioContext.createMediaElementSource(audioElement);
        
        source.connect(analyser);
        analyser.connect(this.audioContext.destination);
        
        const canvas = canvasElement;
        const canvasCtx = canvas.getContext('2d');
        
        analyser.fftSize = 256;
        const bufferLength = analyser.frequencyBinCount;
        const dataArray = new Uint8Array(bufferLength);
        
        const draw = () => {
            const width = canvas.width;
            const height = canvas.height;
            
            requestAnimationFrame(draw);
            
            analyser.getByteFrequencyData(dataArray);
            
            canvasCtx.fillStyle = 'rgb(0, 0, 0)';
            canvasCtx.fillRect(0, 0, width, height);
            
            const barWidth = (width / bufferLength) * 2.5;
            let barHeight;
            let x = 0;
            
            for (let i = 0; i < bufferLength; i++) {
                barHeight = dataArray[i] / 2;
                
                canvasCtx.fillStyle = `rgb(${barHeight + 100}, 50, 50)`;
                canvasCtx.fillRect(x, height - barHeight, barWidth, barHeight);
                
                x += barWidth + 1;
            }
        };
        
        draw();
    }
}

// 导出类
if (typeof module !== 'undefined' && module.exports) {
    module.exports = AudioProcessor;
} else {
    window.AudioProcessor = AudioProcessor;
} 