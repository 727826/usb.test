import usb.core
import usb.util
import struct
import time
import math
import numpy as np
from datetime import datetime
import matplotlib.pyplot as plt

# 配置参数
VENDOR_ID = 0x0424
PRODUCT_ID = 0x4940
USB_PACK_HEADER = b'\xEF\xEF'
RESPONSE_HEADER = b'\xaa\x55\x0b'
EXPECTED_RESPONSE_LEN = 11

# 测试参数配置
TEST_ITERATIONS = 100  # 每种测试的迭代次数
MIN_DATA_SIZE = 16  # 最小测试数据大小 (字节)
MAX_DATA_SIZE = 1024  # 最大测试数据大小 (字节)
DATA_SIZE_STEP = 128  # 数据大小步进
ERROR_TEST_SIZE = 512  # 误码率测试数据大小


def find_device():
    """查找并配置USB设备"""
    dev = usb.core.find(idVendor=VENDOR_ID, idProduct=PRODUCT_ID)
    if dev is None:
        raise ValueError("设备未找到，请检查VID/PID")

    # 设置配置
    dev.set_configuration()

    # 获取端点
    cfg = dev.get_active_configuration()
    intf = cfg[(0, 0)]

    ep_out = usb.util.find_descriptor(
        intf,
        custom_match=lambda e:
        usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_OUT
    )

    ep_in = usb.util.find_descriptor(
        intf,
        custom_match=lambda e:
        usb.util.endpoint_direction(e.bEndpointAddress) == usb.util.ENDPOINT_IN
    )

    if ep_out is None or ep_in is None:
        raise ValueError("端点未找到")

    return dev, ep_out, ep_in


def send_command(ep_out, ep_in, data=b'', timeout=1000):
    """
    发送命令并接收响应，记录传输时间
    返回: (响应数据, 发送时间, 接收时间)
    """
    # 构造协议包
    header = USB_PACK_HEADER
    data_len = len(data)
    len_bytes = struct.pack('<I', data_len)
    packet = header + len_bytes + data

    # 记录发送开始时间
    send_start = time.perf_counter_ns()

    # 发送数据
    ep_out.write(packet)

    # 记录发送结束时间
    send_end = time.perf_counter_ns()

    # 记录接收开始时间
    recv_start = time.perf_counter_ns()

    # 接收响应
    response = ep_in.read(EXPECTED_RESPONSE_LEN, timeout)

    # 记录接收结束时间
    recv_end = time.perf_counter_ns()

    # 计算时间（纳秒转毫秒）
    send_time = (send_end - send_start) / 1e6
    recv_time = (recv_end - recv_start) / 1e6

    return bytes(response), send_time, recv_time


def generate_test_data(size):
    """生成测试数据：随机数据 + 校验序列"""
    # 生成随机数据（90%）
    random_part = bytes(np.random.randint(0, 256, int(size * 0.9), dtype=np.uint8))

    # 生成校验序列（10%）
    check_part = b''
    for i in range(size - len(random_part)):
        check_part += struct.pack('B', i % 256)

    return random_part + check_part


def calculate_error_rate(original, received):
    """计算误码率"""
    if len(original) != len(received):
        return 1.0  # 长度不一致，误码率100%

    error_count = 0
    for i in range(len(original)):
        if original[i] != received[i]:
            error_count += 1

    return error_count / len(original)


def run_performance_test(ep_out, ep_in):
    """运行性能测试：测量不同数据大小下的传输速率"""
    print("\n" + "=" * 50)
    print("开始USB传输性能测试")
    print(f"测试配置: 迭代次数={TEST_ITERATIONS}, 数据大小范围={MIN_DATA_SIZE}-{MAX_DATA_SIZE}字节")
    print("=" * 50)

    # 存储测试结果
    results = []

    # 测试不同大小的数据
    for data_size in range(MIN_DATA_SIZE, MAX_DATA_SIZE + 1, DATA_SIZE_STEP):
        total_send_time = 0
        total_recv_time = 0
        total_bytes_sent = 0
        total_bytes_received = 0
        error_count = 0

        print(f"\n测试数据大小: {data_size}字节")

        for i in range(TEST_ITERATIONS):
            # 生成测试数据
            test_data = generate_test_data(data_size)

            # 发送命令并记录时间
            response, send_time, recv_time = send_command(ep_out, ep_in, test_data)

            # 统计总量
            total_send_time += send_time
            total_recv_time += recv_time
            total_bytes_sent += len(test_data) + 6  # 6字节头部
            total_bytes_received += len(response)

            # 验证响应头
            if response[:3] != RESPONSE_HEADER:
                error_count += 1

        # 计算平均值
        avg_send_time = total_send_time / TEST_ITERATIONS
        avg_recv_time = total_recv_time / TEST_ITERATIONS

        # 计算传输速率 (字节/毫秒 转 MB/s)
        send_rate = (total_bytes_sent / total_send_time) / 1000 if total_send_time > 0 else 0
        recv_rate = (total_bytes_received / total_recv_time) / 1000 if total_recv_time > 0 else 0

        # 计算误码率
        error_rate = error_count / TEST_ITERATIONS

        print(f"平均发送时间: {avg_send_time:.4f} ms")
        print(f"平均接收时间: {avg_recv_time:.4f} ms")
        print(f"发送速率: {send_rate:.2f} MB/s")
        print(f"接收速率: {recv_rate:.2f} MB/s")
        print(f"误码率: {error_rate:.6f} ({error_count}/{TEST_ITERATIONS} 错误)")

        # 存储结果
        results.append({
            'data_size': data_size,
            'send_time': avg_send_time,
            'recv_time': avg_recv_time,
            'send_rate': send_rate,
            'recv_rate': recv_rate,
            'error_rate': error_rate
        })

    return results


def run_error_rate_test(ep_out, ep_in):
    """运行误码率专项测试"""
    print("\n" + "=" * 50)
    print("开始USB传输误码率测试")
    print(f"测试配置: 数据大小={ERROR_TEST_SIZE}字节, 迭代次数={TEST_ITERATIONS}")
    print("=" * 50)

    # 存储测试结果
    error_rates = []
    test_data = generate_test_data(ERROR_TEST_SIZE)

    for i in range(TEST_ITERATIONS):
        # 发送命令并接收响应
        response, _, _ = send_command(ep_out, ep_in, test_data)

        # 计算误码率（仅比较响应头部分）
        error_rate = calculate_error_rate(RESPONSE_HEADER, response[:3])
        error_rates.append(error_rate)

        if error_rate > 0:
            print(f"测试 {i + 1}/{TEST_ITERATIONS}: 误码率 {error_rate:.6f} - 检测到错误!")
        else:
            print(f"测试 {i + 1}/{TEST_ITERATIONS}: 误码率 0.000000 - 无错误")

    # 计算统计信息
    avg_error_rate = sum(error_rates) / len(error_rates)
    max_error_rate = max(error_rates)
    min_error_rate = min(error_rates)

    print("\n误码率测试结果摘要:")
    print(f"平均误码率: {avg_error_rate:.8f}")
    print(f"最大误码率: {max_error_rate:.8f}")
    print(f"最小误码率: {min_error_rate:.8f}")

    return error_rates


def plot_results(results):
    """可视化测试结果"""
    if not results:
        return

    sizes = [r['data_size'] for r in results]
    send_rates = [r['send_rate'] for r in results]
    recv_rates = [r['recv_rate'] for r in results]
    error_rates = [r['error_rate'] for r in results]

    plt.figure(figsize=(15, 10))

    # 传输速率图
    plt.subplot(2, 1, 1)
    plt.plot(sizes, send_rates, 'o-', label='发送速率')
    plt.plot(sizes, recv_rates, 's-', label='接收速率')
    plt.title('USB传输速率 vs 数据大小')
    plt.xlabel('数据大小 (字节)')
    plt.ylabel('传输速率 (MB/s)')
    plt.grid(True)
    plt.legend()

    # 误码率图
    plt.subplot(2, 1, 2)
    plt.plot(sizes, error_rates, 'r*-', label='误码率')
    plt.title('误码率 vs 数据大小')
    plt.xlabel('数据大小 (字节)')
    plt.ylabel('误码率')
    plt.yscale('log')  # 对数刻度更好显示低误码率
    plt.grid(True)
    plt.legend()

    plt.tight_layout()

    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    plt.savefig(f'usb_test_results_{timestamp}.png')
    print(f"测试结果图表已保存为: usb_test_results_{timestamp}.png")


def main():
    """主函数"""
    print("USB传输速率与误码率测试工具")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    try:
        # 查找并初始化设备
        dev, ep_out, ep_in = find_device()
        print("设备连接成功")

        # 运行性能测试
        perf_results = run_performance_test(ep_out, ep_in)

        # 运行误码率专项测试
        error_results = run_error_rate_test(ep_out, ep_in)

        # 可视化结果
        plot_results(perf_results)
        print(f"误码率测试结果: {error_results:.8f}")

    except Exception as e:
        print(f"测试过程中发生错误: {str(e)}")
    finally:
        # 释放设备
        usb.util.dispose_resources(dev)
        print("设备已释放")
        print(f"测试结束时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")


if __name__ == "__main__":
    main()