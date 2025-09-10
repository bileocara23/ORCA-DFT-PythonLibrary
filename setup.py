from setuptools import setup, find_packages

setup(
    name='FuncOrca',
    version='1.0',
    description="this library is used for data analisys of ORCA *.out's",
    author="Jose Gabriel Aulisio de Oliveira",
    author_email="joseg.aulisio@gmail.com",
    packages=find_packages(),
    package_data={'FuncOrca': ['*']},
    install_requires=[''],  
)
