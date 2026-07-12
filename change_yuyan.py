import argparse
import os


def process_pose_file(input_txt, output_txt=None):
    """
    处理 pose txt：
    输入格式：
    image_name lon lat alt roll pitch yaw

    输出规则：
    - roll = 0.0
    - pitch = 0.0
    - yaw = -yaw
    """
    if output_txt is None:
        base, ext = os.path.splitext(input_txt)
        output_txt = base + "_processed" + ext

    if not os.path.isfile(input_txt):
        raise FileNotFoundError(f"输入文件不存在: {input_txt}")

    processed_lines = []
    total = 0
    skipped = 0

    with open(input_txt, "r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue

            parts = line.split()
            if len(parts) != 7:
                print(f"跳过第 {line_num} 行，字段数不是 7: {line}")
                skipped += 1
                continue

            img_name = parts[0]
            lon = parts[1]
            lat = parts[2]
            alt = parts[3]

            try:
                yaw = float(parts[6])
            except ValueError:
                print(f"跳过第 {line_num} 行，yaw 无法解析: {line}")
                skipped += 1
                continue

            new_line = f"{img_name} {lon} {lat} {alt} 0.0 0.0 {-yaw}"
            processed_lines.append(new_line)
            total += 1

    with open(output_txt, "w", encoding="utf-8") as f:
        for line in processed_lines:
            f.write(line + "\n")

    print(f"处理完成")
    print(f"输入文件: {input_txt}")
    print(f"输出文件: {output_txt}")
    print(f"成功处理: {total} 行")
    print(f"跳过: {skipped} 行")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "input_txt",
        nargs="?",
        default="/media/amax/AE0E2AFD0E2ABE69/datasets/poses/0423.txt",
        help="输入的 pose txt 文件路径"
    )
    parser.add_argument(
        "-o", "--output_txt",
        default="/media/amax/AE0E2AFD0E2ABE69/datasets/poses/0423_1.txt",
        help="输出 txt 文件路径"
    )

    args = parser.parse_args()
    process_pose_file(args.input_txt, args.output_txt)