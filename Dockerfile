FROM public.ecr.aws/lambda/python:3.11

ENV MPLCONFIGDIR=/tmp/matplotlib

COPY requirements-lambda.txt ${LAMBDA_TASK_ROOT}/
RUN pip install --no-cache-dir --only-binary=:all: -r ${LAMBDA_TASK_ROOT}/requirements-lambda.txt

COPY backend/ ${LAMBDA_TASK_ROOT}/backend/
COPY simulator/ ${LAMBDA_TASK_ROOT}/simulator/
COPY validation/ ${LAMBDA_TASK_ROOT}/validation/
COPY lambda_handler.py ${LAMBDA_TASK_ROOT}/

CMD ["lambda_handler.handler"]