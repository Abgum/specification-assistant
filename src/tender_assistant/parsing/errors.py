class DocumentError(Exception):
    """The file cannot be used. The message is shown to the user in Turkish."""


class ScannedPdfError(DocumentError):
    pass


class UnreadableDocumentError(DocumentError):
    pass


class NoClausesError(DocumentError):
    pass
