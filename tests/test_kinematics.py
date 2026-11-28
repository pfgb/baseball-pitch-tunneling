def test_environment_and_package_import():
    """Verify that the tunneling package can be imported.  """
    import tunneling

    assert tunneling is not None