FROM python:3.13

# Build context: the repository root (see docker-compose.yml). The dashboard
# imports the simulation kernels from ../abm, so both folders are copied.
COPY ./dashboard/requirements.txt /requirements.txt
RUN pip install -r /requirements.txt && \
    rm requirements.txt

COPY ./abm/ /measles-school-cost/abm/
COPY ./dashboard/ /measles-school-cost/dashboard/

EXPOSE 8050
WORKDIR /measles-school-cost/dashboard/

# Compile the Numba kernels once here: they are cached next to abm/*.py, so
# each worker loads them in a fraction of a second instead of compiling.
# Importing the app also simulates the default page's scenarios and saves them
# (precomputed/, see app_prerender.py): every worker reads them at startup, so
# the page opens with its results instead of simulating them first.
RUN python -c "import app"

CMD ["gunicorn", "-c", "./gunicorn_conf.py", "app:server" ]
