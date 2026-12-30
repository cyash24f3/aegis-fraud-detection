def pytest_addoption(parser):
    parser.addoption("--services", action="store_true", help="Start disposable Docker services")
