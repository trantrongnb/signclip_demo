from pathlib import Path
import subprocess
import argparse
import yaml
import pandas as pd


parser = argparse.ArgumentParser()
parser.add_argument('-o', '--overwrite', required=False, action='store_true', help='whether to overwrite existing testing logs')
args = parser.parse_args()

tasks_path = 'projects/retri/signclip_asl/'
# tasks = [
#     'test_asl_signs',
#     'test_asl_signs_full',
#     'test_asl_signs_face',
#     'test_asl_signs_face_conv',
#     'test_asl_signs_face_dropout_0.2',
#     'test_asl_signs_face_dropout_0.4',
#     'test_asl_signs_face_dropout_0.8',
#     'test_asl_signs_face_b',
# ]
# notes = [
#     'pose without face',
#     'pose with full face',
#     'pose with selected face points (nose, lips, eyes)',
#     'pose with selected face points + 2xconv1d',
#     'pose with selected face points + dropout=0.2',
#     'pose with selected face points + dropout=0.4',
#     'pose with selected face points + dropout=0.8',
#     'increase batch size from 128 to 250',
# ]

tasks=[
    'test_asl_citizen_finetune',
    # 'test_asl_signs_full',
    # 'test_asl_signs_face',
    # 'test_asl_signs_face_dropout_0.2',
    # 'test_asl_signs_face_dropout_0.4',
]

notes=[
    'reduce_face',
    # 'pose with full face',
    # 'pose with selected face points (nose, lips, eyes)',
    # 'pose with selected face points + dropout=0.2',
    # 'pose with selected face points + dropout=0.4'
]

results = {}
for task in tasks:
    task_path = tasks_path + task + '.yaml'
    config = yaml.safe_load(Path(task_path).read_text())
    log_path = f"{config['eval']['save_path']}/test.log"
    command = f'python locallaunch.py {task_path} --jobtype local_predict'

    print(command)

    if args.overwrite or (not Path(log_path).is_file()):
        Path(log_path).parent.mkdir(exist_ok=True, parents=True)
        with open(log_path, 'w') as f:
            subprocess.run(command, shell=True, stdout=f)

    result = {}
    with open(log_path, 'r') as f:
        prev_line = ''
        for line in f.readlines():
            line = line.strip()
            if prev_line.startswith('text to video'):
                prefix = 'T2V'
            elif prev_line.startswith('video to text'):
                prefix = 'V2T'
            else:
                prev_line = line
                continue

            metrics = line.split(' - ')
            for metric in metrics:
                name, value = metric.split(': ')
                result[f'{prefix}_{name}'] = value

            prev_line = line

    results[task] = result

df = pd.DataFrame.from_dict(results, orient='index')

cols = ['T2V_P@1', 'T2V_P@5', 'T2V_P@10', 'T2V_Median R', 
        'V2T_R@1', 'V2T_R@5', 'V2T_R@10', 'V2T_Median R']

# chỉ giữ cột tồn tại (tránh crash nếu thiếu metric)
df = df[[c for c in cols if c in df.columns]]

task2note = dict(zip(tasks, notes))
df['notes'] = df.index.map(task2note)

print(df)
df.to_csv('results_asl_citizen.csv')
