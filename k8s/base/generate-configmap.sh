#!/bin/bash
set -e

# Путь к исходному params.yaml
PARAMS_FILE="params.yaml"
# Путь для выходного configmap.yaml
OUTPUT_FILE="k8s/configmap.yaml"

if [ ! -f "$PARAMS_FILE" ]; then
    echo "Error: $PARAMS_FILE not found"
    exit 1
fi

# Создаём директорию, если её нет
mkdir -p k8s

# 1. Генерируем "шапку" ConfigMap. 
# Символ | после params.yaml указывает YAML, что далее идет многострочный текст
cat <<EOF > "$OUTPUT_FILE"
apiVersion: v1
kind: ConfigMap
metadata:
  name: ml-training-params
data:
  params.yaml: |
EOF

# 2. Добавляем содержимое params.yaml, делая отступ в 4 пробела для каждой строки.
# Команда tr -d '\r' удаляет невидимые символы возврата каретки (Windows CRLF), 
# которые были в вашем выводе (\r\n) и могут ломать парсинг в Linux-контейнерах.
sed 's/^/    /' "$PARAMS_FILE" | tr -d '\r' >> "$OUTPUT_FILE"

echo "Generated $OUTPUT_FILE from $PARAMS_FILE"