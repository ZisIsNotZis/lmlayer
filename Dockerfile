FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app.py core.py tool.py util.py private_deploy.py ./
COPY db/ db/
USER 65532:65532
EXPOSE 8000
CMD ["python", "-m", "private_deploy", "--container"]
