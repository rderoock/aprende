# Security

Report security problems privately through GitHub: the Security tab, then "Report a vulnerability". Please don't open a public issue.

What Aprende adds to [Sala's threat model](https://github.com/rderoock/comun/blob/main/THREAT-MODEL.md): the computer that trains sees the decrypted samples in memory for as long as training runs. Use one the group trusts, with swap off. A compromised one could copy the samples, and nothing in Aprende can prevent that. It has not been audited.
