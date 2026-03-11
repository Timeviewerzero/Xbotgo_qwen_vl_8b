#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
视频分析脚本 - 使用本地部署的Qwen3-VL-8b模型以2 FPS分析视频
"""

import cv2
import time
import argparse
import numpy as np
from vllm import LLM, SamplingParams
from PIL import Image
import base64
import requests
import json
import os

class VideoAnalyzer:
    def __init__(self, model_url="http://localhost:8000/v1", model_name="Qwen/Qwen3-VL-8B-Instruct"):
        """
        初始化视频分析器
        :param model_url: vLLM服务地址
        :param model_name: 模型名称
        """
        self.model_url = model_url
        self.model_name = model_name
        self.client = None
        self.sampling_params = SamplingParams(
            temperature=0.7,
            top_p=0.9,
            max_tokens=512,
            stop=["<|im_end|>"]
        )

    def connect_to_model(self):
        """连接到本地部署的模型"""
        try:
            # 测试连接
            response = requests.get(f"{self.model_url}/health")
            if response.status_code == 200:
                print(f"成功连接到模型服务: {self.model_url}")
                return True
            else:
                print(f"无法连接到模型服务，状态码: {response.status_code}")
                return False
        except Exception as e:
            print(f"连接模型服务时出错: {e}")
            return False

    def encode_image(self, image):
        """将图像编码为base64"""
        _, buffer = cv2.imencode('.jpg', image)
        return base64.b64encode(buffer).decode('utf-8')

    def analyze_frame(self, image, prompt):
        """
        分析单个视频帧
        :param image: 视频帧（numpy数组）
        :param prompt: 分析提示
        :return: 模型响应
        """
        try:
            # 将图像转换为base64
            image_base64 = self.encode_image(image)

            # 构建请求
            payload = {
                "model": self.model_name,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": image_base64},
                            {"type": "text", "text": prompt}
                        ]
                    }
                ],
                "temperature": 0.7,
                "max_tokens": 512,
                "stop": ["<|im_end|>"]
            }

            # 发送请求
            response = requests.post(
                f"{self.model_url}/chat/completions",
                json=payload,
                headers={"Content-Type": "application/json"}
            )

            if response.status_code == 200:
                result = response.json()
                return result["choices"][0]["message"]["content"]
            else:
                print(f"模型推理出错，状态码: {response.status_code}")
                return None

        except Exception as e:
            print(f"分析帧时出错: {e}")
            return None

    def analyze_video(self, video_path, output_path=None, prompt=None):
        """
        分析视频文件
        :param video_path: 视频文件路径
        :param output_path: 输出文件路径（可选）
        :param prompt: 分析提示（如果为None，使用默认提示词）
        """
        # 如果没有提供提示词，使用默认的篮球持球检测提示词
        if prompt is None:
            prompt = """
            你是一个专业的图像分析助手。请严格按以下规则执行任务：

            1. 仅检测并定位那些**正在主动持球**的人员 —— 即手部与球体有明确接触，且球未被地面/他人/设备支撑。
            2. 球的类型限定为：篮球（basketball）。
            3. 忽略任何"球在空中"、"刚脱手"、"即将接球"或"球在脚边/地上"的情况 —— 必须是"正在持握"状态。
            4. 对每个符合标准的持球人，请提取：
               - 身穿球衣的主色调（从以下选项选择：red, blue, white, black, green, yellow；若无法判断则用 "unknown"）
               - 球衣背部或正面清晰可见的数字（若模糊、遮挡、无号码，则用 "unknown"）
            5. 坐标必须归一化到 1000x1000 尺寸空间（即 x1, y1, x2, y2 ∈ [0, 1000]，使用整数坐标）。
            6. 若图像中没有任何人符合"正在持球"的条件 → 返回空列表 []。
            7. 绝对不要猜测或推断；仅报告视觉上清晰可辨的信息。

            输出格式必须为 JSON 列表，结构如下：

            [
            {
                "bbox_2d": [x1, y1, x2, y2],
                "label": "person_with_ball",
                "jersey_color": "color_name",
                "jersey_number": "number_or_unknown"
            }
            ]

            请仔细检查每一帧/图像，确保只包含真正持球的人。
            """

        # 打开视频文件
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            print(f"无法打开视频文件: {video_path}")
            return

        # 获取视频信息
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = total_frames / fps

        print(f"视频信息: {video_path}")
        print(f"总帧数: {total_frames}, FPS: {fps:.2f}, 时长: {duration:.2f}秒")
        print(f"将以2 FPS的速度分析，预计处理 {int(duration * 2)} 帧")

        # 计算帧间隔（每0.5秒处理一帧）
        frame_interval = int(fps / 2)

        # 存储分析结果
        results = []

        frame_count = 0
        processed_count = 0

        start_time = time.time()

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # 每隔frame_interval帧处理一次
            if frame_count % frame_interval == 0:
                processed_count += 1

                print(f"\r处理进度: {processed_count}/{int(duration * 2)} 帧 ({processed_count/int(duration * 2)*100:.1f}%)", end="")

                # 分析当前帧
                result = self.analyze_frame(frame, prompt)
                if result:
                    timestamp = frame_count / fps
                    try:
                        # 尝试解析JSON结果
                        json_result = json.loads(result)
                        results.append({
                            "timestamp": timestamp,
                            "frame": frame_count,
                            "analysis": json_result
                        })
                    except json.JSONDecodeError:
                        # 如果解析失败，保留原始文本结果
                        results.append({
                            "timestamp": timestamp,
                            "frame": frame_count,
                            "analysis": result
                        })

                # 控制处理速度，确保大约2 FPS
                time.sleep(0.5)

        end_time = time.time()
        total_time = end_time - start_time

        print(f"\n处理完成!")
        print(f"总处理时间: {total_time:.2f}秒")
        print(f"平均每帧处理时间: {total_time/processed_count:.2f}秒")

        # 保存结果
        if output_path:
            self.save_results(results, output_path)

        cap.release()
        return results

    def save_results(self, results, output_path):
        """保存分析结果为JSON格式"""
        # 创建一个包含所有结果的字典
        output_data = {
            "video_info": {
                "path": output_path,
                "total_frames": len(results),
                "analysis_timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
            },
            "frames": results
        }

        # 保存为JSON文件
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, ensure_ascii=False, indent=2)
        print(f"结果已保存到: {output_path}")

def main():
    parser = argparse.ArgumentParser(description="使用Qwen3-VL-8b分析视频")
    parser.add_argument("--video", required=True, help="视频文件路径")
    parser.add_argument("--output", help="输出结果文件路径")
    parser.add_argument("--prompt", default="请描述这个场景", help="分析提示")
    parser.add_argument("--model-url", default="http://localhost:8000/v1", help="模型服务URL")

    args = parser.parse_args()

    # 创建分析器实例
    analyzer = VideoAnalyzer(model_url=args.model_url)

    # 连接到模型
    if not analyzer.connect_to_model():
        print("无法连接到模型服务，请确保vLLM服务正在运行")
        return

    # 分析视频
    output_path = args.output if args.output else f"{os.path.splitext(args.video)[0]}_analysis.txt"
    analyzer.analyze_video(args.video, output_path, args.prompt)

if __name__ == "__main__":
    main()