-- The image runs this as SYSDBA on every start, so each statement is safe to repeat.
WHENEVER SQLERROR EXIT FAILURE
ALTER SESSION SET CONTAINER = FREEPDB1;

-- The lite image ships without a USERS tablespace, and VECTOR and JSON columns cannot live in SYSTEM.
CREATE BIGFILE TABLESPACE IF NOT EXISTS pageindex DATAFILE '/opt/oracle/oradata/pageindex.dbf'
    SIZE 256M AUTOEXTEND ON NEXT 256M;

CREATE USER IF NOT EXISTS pageindex IDENTIFIED BY pageindex
    DEFAULT TABLESPACE pageindex QUOTA UNLIMITED ON pageindex;
GRANT DB_DEVELOPER_ROLE TO pageindex;
