#!/usr/bin/env bash

set -euo pipefail

## Goodwin oscillator
#python src/train.py --config src/configs/goodwin/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/goodwin/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/goodwin/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/goodwin/koopman_baseline_grassmann_true

## Lorenz-63 system
#python src/train.py --config src/configs/lorenz/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/lorenz/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/lorenz/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/lorenz/koopman_baseline_grassmann_true

## Dysts chaotic systems
#python src/train.py --config src/configs/chua/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/chua/koopman_baseline_grassmann_false
python src/train.py --config src/configs/chua/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/chua/koopman_baseline_grassmann_true
#python src/train.py --config src/configs/dadras/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/dadras/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/dadras/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/dadras/koopman_baseline_grassmann_true
#python src/train.py --config src/configs/lu_chen_cheng/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/lu_chen_cheng/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/lu_chen_cheng/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/lu_chen_cheng/koopman_baseline_grassmann_true
#python src/train.py --config src/configs/shimizu_morioka/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/shimizu_morioka/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/shimizu_morioka/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/shimizu_morioka/koopman_baseline_grassmann_true

## Duffing double-well oscillator
#python src/train.py --config src/configs/duffing/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/duffing/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/duffing/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/duffing/koopman_baseline_grassmann_true

## Competitive Lotka–Volterra
#python src/train.py --config src/configs/lotka_volterra/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/lotka_volterra/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/lotka_volterra/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/lotka_volterra/koopman_baseline_grassmann_true

## Reaching
#python src/train.py --config src/configs/monkey_reaching/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/monkey_reaching/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/monkey_reaching/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/monkey_reaching/koopman_baseline_grassmann_true

## PAMY2 pneumatic robot arm
#python src/train.py --config src/configs/PAMy2/koopman_baseline.yaml --model_file src/model/koopman_baseline.py --model_class KoopmanAutoencoder --outdir outputs/PAMy2/koopman_baseline_grassmann_false
#python src/train.py --config src/configs/PAMy2/koopman_baseline_grassmann.yaml --model_file src/model/koopman_grassmann_ae.py --model_class GrassmannKoopmanAutoencoder --outdir outputs/PAMy2/koopman_baseline_grassmann_true
